"""Educator tools that save and delete New Quizzes questions.

The question formats and the mapping to Canvas are in
``core/new_quiz_schema.py``; quiz-level tools and the rules about published
quizzes are in ``tools/new_quizzes.py``. Nothing here reads student answers.

Creating and updating share one tool, so the long question schema is loaded
once. Every write is checked by listing the quiz's questions again: the API
stores many wrong shapes without an error.
"""

import asyncio
import functools
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Annotated, Any
from weakref import WeakKeyDictionary

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from ..core.client import make_canvas_request
from ..core.new_quiz_blanks import unanswered_markers
from ..core.new_quiz_schema import (
    AnyNewQuestion,
    NewQuizQuestionInput,
    answer_ids,
    clean_item,
    differences,
    edit_refusal,
    formatting_changes,
    item_view,
    question_html_error,
    question_type,
    to_item,
)
from ..core.quiz_question_schema import HTML_FIELDS, strings
from ..core.untrusted_content import (
    FENCE_LEAK_ERROR,
    contains_fence_markers,
    fence_untrusted,
    fence_untrusted_inline,
)
from ..core.validation import numeric_id_error, validate_params
from ..core.write_confirmation import (
    ConfirmationGuard,
    preview_with_token,
    redeem_confirmation,
    unconfirmed_write_warning,
)
from ..core.write_failure import may_have_written, write_failure
from .new_quizzes import (
    compact_json,
    fetch_items,
    item_backup,
    item_sha256,
    open_new_quiz,
    points_text,
    settings_sha256,
    stem_preview,
    stimulus_note,
    write_refusal,
)

_DELETE_NEW_QUESTION_GUARD = ConfirmationGuard(nothing_done="Nothing was deleted.")

Position = Annotated[int, Field(ge=1, le=1000)]

_WRITE_LOCKS: "WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = WeakKeyDictionary()


def _one_at_a_time(tool: Callable[..., Awaitable[str]]) -> Callable[..., Awaitable[str]]:
    """Run question writes one after another.

    A new question's place comes from a list read first. Calls sent at the same
    time would all read the same list, and the quiz would end up reversed.
    """
    @functools.wraps(tool)
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        async with _WRITE_LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock()):
            return await tool(*args, **kwargs)

    return wrapper


def _position_for(place: int, items: list[dict[str, Any]]) -> int:
    """Canvas's position number for the Nth place; its numbers can have gaps after a delete."""
    if place <= len(items):
        return int(items[place - 1].get("position") or place)
    return max([len(items), *(int(i.get("position") or 0) for i in items)]) + 1


def _find(items: list[dict[str, Any]], question_id: Any) -> dict[str, Any] | None:
    return next((i for i in items if str(i.get("id")) == str(question_id)), None)


def _summary(item: dict[str, Any], items: list[dict[str, Any]], quiz: dict[str, Any]) -> list[str]:
    places = [i.get("position") for i in items]
    lines = [
        f"  Question ID: {item.get('id')}",
        f"  Type: {question_type(item)}",
        f"  Points: {item.get('points_possible')}",
        f"  Place: {items.index(item) + 1} of {len(items)}",
        f"  Text: {stem_preview(item)}",
        f"  All question points: {points_text(quiz, items)}",
    ]
    if shared := [str(p) for p, n in Counter(p for p in places if p is not None).items() if n > 1]:
        lines.append(f"  ⚠️  Canvas lists more than one question at position {', '.join(shared)}. Check the order in Canvas.")
    return lines


def _default_note(question: AnyNewQuestion) -> list[str]:
    if question.question_type in ("multiple_answers", "matching") and getattr(question, "partial_credit", None) is None:
        penalty = ", and wrong picks cancel right ones" if question.question_type == "multiple_answers" else ""
        return [f"  Grading: partial credit{penalty}. Pass partial_credit=false for all or nothing."]
    if question.question_type == "fill_in_the_blank":
        return ["  Grading: each blank is worth an equal share of the points."]
    if question.question_type == "categorization":
        return ["  Grading: all or nothing. For partial credit, change the question in Canvas."]
    return []


def _marker_note(question: AnyNewQuestion) -> list[str]:
    names = ", ".join(f"[{n}]" for n in unanswered_markers(question))
    return [f"  Note: {names} in the text is no blank, so students see it as it is."] if names else []


def _kept_lines(question: AnyNewQuestion, stored: dict[str, Any]) -> list[str]:
    """Wrong options that stay because the update left them out; easy to miss when a question is rewritten."""
    view = item_view(stored)
    return [
        f"  Kept {field}: {fence_untrusted_inline(compact_json(view[field]), 'quiz answer')} Pass [] to remove them."
        for field in ("distractors", "word_bank_extras")
        if field in type(question).model_fields and getattr(question, field) is None and view.get(field)
    ]


_ENTITY = re.compile(r"&(?:lt|gt|amp|quot|apos|nbsp|#\d{1,7}|#x[0-9a-f]{1,6});", re.IGNORECASE)


def _entity_note(question: AnyNewQuestion) -> list[str]:
    """Plain-text answers that were escaped like HTML: students would see the ``&lt;`` itself."""
    texts = [t for field, t in strings(question.model_dump()) if field not in HTML_FIELDS and field not in ("title", "grading_notes")]
    found = [t for t in texts if _ENTITY.search(t)]
    if not found:
        return []
    return [
        f"  ⚠️  Students see {fence_untrusted_inline(compact_json(found[:5]), 'quiz answer')} exactly like that, because these "
        "fields are plain text. If you meant < and >, send the question again with the plain characters."
    ]


def _regex_note(question: AnyNewQuestion) -> list[str]:
    if not any(getattr(b, "match", None) == "regex" for b in getattr(question, "blanks", [])):
        return []
    return ["  Note: the regex was not tried on its example. Try it in Canvas's Preview."]


_PART = {"matching": "pair", "fill_in_the_blank": "blank", "categorization": "item"}


def register_new_quiz_question_tools(mcp: FastMCP) -> None:
    """Register New Quizzes question tools (educator)."""

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=False))
    @validate_params
    @_one_at_a_time
    async def save_new_quiz_question(
        course_identifier: str | int,
        quiz_id: str | int,
        question: NewQuizQuestionInput,
        question_id: str | int | None = None,
        position: Position | None = None,
        allow_duplicate: bool = False,
        expect_question_sha256: str | None = None,
    ) -> str:
        """Add a question to an unpublished New Quiz, or replace one when question_id is given.

        Set question.question_type first; it decides the other fields:
        multiple_choice, multiple_answers, true_false, fill_in_the_blank,
        matching, categorization, ordering, numerical or essay. For several questions call this once per question,
        in order, and wait for each result before the next. Without question_id it refuses a question whose type and text
        the quiz already has.

        To replace: read it with get_new_quiz (question_id) and send the whole
        question. Title, feedback and options are kept when left out; ""
        clears text. Answers and pairs left out are removed. Pass an answer's
        id when rewording it. The type can't change: delete the question and
        add a new one instead.

        question_text, html and all feedback are HTML: write code's < and > as
        &lt; and &gt; there. An answer's text, and both sides of a matching
        pair, are plain text and need no escaping. So are blanks, words,
        categories and items.

        fill_in_the_blank: write each blank as [name] in question_text, e.g.
        "An int has [bits] bits.", and describe [bits] in blanks.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: The New Quiz's ID, which is its assignment ID
            question: The complete question, with its answers
            question_id: Replace this question; leave out to add one
            position: Place in the quiz, 1 for first; default last, or unchanged
            allow_duplicate: Add it even if the quiz has the same question already
            expect_question_sha256: question_sha256 when you read it; refuse if it changed
        """
        if id_error := numeric_id_error(quiz_id=quiz_id, question_id=question_id):
            return id_error
        if any(contains_fence_markers(text) for _, text in strings(question.model_dump())):
            return FENCE_LEAK_ERROR
        if error := question_html_error(question):
            return error
        if question_id is None and expect_question_sha256 is not None:
            return "❌ expect_question_sha256 only applies with question_id. Nothing was written."
        opened = await open_new_quiz(course_identifier, quiz_id)
        if isinstance(opened, str):
            return opened
        if refusal := write_refusal(opened):
            return refusal
        items = await fetch_items(opened.course_id, quiz_id)
        if isinstance(items, str):
            return f"{items}\nNothing was written."

        current = None
        if question_id is not None:
            current = _find(items, int(question_id))
            if current is None:
                return f"❌ New Quiz {quiz_id} has no question with ID {question_id}. Nothing was written."
            if expect_question_sha256 is not None and expect_question_sha256.strip().lower() != item_sha256(current):
                return (
                    "❌ The question changed since it was read. Nothing was written. Read it again (get_new_quiz with "
                    "question_id), then retry."
                )
            if reason := edit_refusal(current):
                return f"❌ This question can't be changed here: {reason}. Nothing was written. Change it in Canvas."
            if question_type(current) != question.question_type:
                return (
                    f"❌ This is a {question_type(current)} question, and its type can't be changed. Nothing was written. "
                    + ("\n".join(["", *stimulus_note(current)]) or "Delete it and add a new one.")
                )
        payload, error = to_item(question, current)
        if error:
            return error
        wanted = item_view(clean_item(payload))
        places = len(items) + (0 if current else 1)
        if position is not None:
            if position > places:
                return f"❌ position must be 1 to {places}. Nothing was written."
            payload["position"] = _position_for(position, items)
        elif current is None:
            payload["position"] = _position_for(places, items)
        if current is None and not allow_duplicate:
            for other in items:
                if question_type(other) == question.question_type and item_view(other)["question_text"] == wanted["question_text"]:
                    return (
                        f"❌ The quiz already has a question of this type with the same text (question ID {other.get('id')}). "
                        "Nothing was written. The answers were not compared: if yours is a different question, pass "
                        "allow_duplicate=True. question_id would overwrite the existing one."
                    )

        path = f"/courses/{opened.course_id}/quizzes/{quiz_id}/items"
        if current is None:
            response = await make_canvas_request("post", path, data={"item": payload}, api_root="quiz")
        else:
            response = await make_canvas_request("patch", f"{path}/{current['id']}", data={"item": payload}, api_root="quiz")
        what = "the new question" if current is None else "the question update"
        facts = {"Quiz ID": quiz_id, "Question ID": question_id}
        if not isinstance(response, dict) or "error" in response:
            return write_failure(
                "adding the question" if current is None else "updating the question", what, response, facts,
                maybe="It may have been saved. Read the quiz again (get_new_quiz) before you retry.",
            )
        saved_id = current["id"] if current else response.get("id")
        facts["Question ID"] = saved_id
        if not saved_id:
            return unconfirmed_write_warning(
                what, facts, "Canvas answered without a question ID. Read the quiz again (get_new_quiz) before you retry.")
        after = await fetch_items(opened.course_id, quiz_id)
        stored = _find(after, saved_id) if isinstance(after, list) else None
        if isinstance(after, str) or stored is None:
            return unconfirmed_write_warning(
                what, {**facts, "Reason": after if isinstance(after, str) else "the quiz doesn't list it"},
                "Canvas accepted the request but the question could not be read back. Check the quiz in Canvas.",
            )
        wrong = differences(wanted, item_view(stored))
        if wrong:
            return unconfirmed_write_warning(
                what, {**facts, "Stored differently than sent": ", ".join(wrong)},
                "The question exists, but Canvas changed these parts. Open it in Canvas and check it.",
            )
        course = f"New Quiz {opened.title} in {opened.course}"
        lines = [f"✅ Added a question to {course}." if current is None else f"✅ Replaced question {saved_id} in {course}."]
        lines += _summary(stored, after, opened.quiz)
        if current is None:
            lines += _default_note(question)
        else:
            fields = differences(item_view(stored), item_view(current))
            fields += [f"{f} (formatting or spacing only)" for f in formatting_changes(stored, current) if f not in fields]
            if position is not None and after.index(stored) != items.index(current):
                fields.append("position")
            lines.append(f"  Changed: {', '.join(fields) or 'nothing (already as requested)'}")
            if removed := len(answer_ids(current) - answer_ids(stored)):
                lines.append(f"  Removed {removed} {_PART.get(question.question_type, 'answer')}(s) that weren't sent.")
            if not fields and formatting_changes(clean_item(payload), stored):
                lines.append("  Canvas kept its own HTML. It reads the same but is formatted differently from yours.")
            lines += _kept_lines(question, stored)
        lines += [*_entity_note(question), *_marker_note(question), *_regex_note(question)]
        if position is not None and after.index(stored) + 1 != position:
            lines.append(f"  ⚠️  You asked for place {position}. Drag the question into place in Canvas.")
        lines += [
            f"  question_sha256: {item_sha256(stored)}",
            "  Verified by reading the question back from Canvas.",
        ]
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    @validate_params
    @_one_at_a_time
    async def delete_new_quiz_question(
        course_identifier: str | int,
        quiz_id: str | int,
        question_id: str | int,
        confirmation_token: str | None = None,
    ) -> str:
        """Delete one question from an unpublished New Quiz. Two-step: preview first, then confirm with the token.

        Permanent: Canvas has no undo for it. The preview shows the whole
        question as JSON, as a backup.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: The New Quiz's ID, which is its assignment ID
            question_id: Question ID (from get_new_quiz)
            confirmation_token: Token from the preview call; omit to preview
        """
        if id_error := numeric_id_error(quiz_id=quiz_id, question_id=question_id):
            return id_error
        opened = await open_new_quiz(course_identifier, quiz_id)
        if isinstance(opened, str):
            return opened
        if refusal := write_refusal(opened):
            return refusal
        items = await fetch_items(opened.course_id, quiz_id)
        if isinstance(items, str):
            return f"{items}\nNothing was deleted."
        item = _find(items, int(question_id))
        if item is None:
            return f"❌ New Quiz {quiz_id} has no question with ID {question_id}. Nothing was deleted."
        if item.get("entry_type") != "Item" or item.get("status") == "immutable":
            return f"❌ This question can't be deleted here: {edit_refusal(item)}. Nothing was deleted. Delete it in Canvas."

        fingerprint = _DELETE_NEW_QUESTION_GUARD.fingerprint(
            "delete_new_quiz_question", opened.course_id, opened.quiz_id, str(item["id"]),
            item_sha256(item), settings_sha256(opened.quiz),
        )
        if not confirmation_token:
            preview = "\n".join([
                f"Would delete this question from New Quiz {opened.title} in {opened.course}",
                *_summary(item, items, opened.quiz),
                *stimulus_note(item),
                "  ⚠️  Permanent: Canvas can't restore a deleted question. Its backup:",
                fence_untrusted(compact_json(item_backup(item)), "question backup"),
            ])
            return preview_with_token(
                _DELETE_NEW_QUESTION_GUARD, fingerprint, "delete_new_quiz_question", preview
            )
        if error := redeem_confirmation(_DELETE_NEW_QUESTION_GUARD, confirmation_token, fingerprint):
            return error
        response = await make_canvas_request(
            "delete", f"/courses/{opened.course_id}/quizzes/{quiz_id}/items/{item['id']}", api_root="quiz"
        )
        facts = {"Quiz ID": quiz_id, "Question ID": question_id}
        if isinstance(response, dict) and "error" in response and not may_have_written(response):
            return write_failure(f"deleting question {question_id}", "the question deletion", response, facts)
        left = await fetch_items(opened.course_id, quiz_id)
        if isinstance(left, str) or _find(left, item["id"]) is not None:
            return unconfirmed_write_warning(
                "the question deletion", facts,
                f"The question list {'could not be read' if isinstance(left, str) else 'still shows it'}. Check the quiz "
                "in Canvas.",
            )
        return "\n".join([
            f"✅ Deleted question {question_id} from New Quiz {opened.title}. {len(left)} question(s) left.",
            f"  All question points: {points_text(opened.quiz, left)}",
            "  The backup is in the preview above.",
            "  Verified: the quiz no longer lists the question.",
        ])

