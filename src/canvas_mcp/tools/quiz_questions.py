"""Educator tools that create, update and delete Classic quiz questions.

Schemas, Canvas's parser quirks and the field mapping are in
``core/quiz_question_schema.py``; quiz-level tools and the published-quiz
snapshot rule are in ``tools/quizzes.py``. Nothing here reads submissions.
"""

import json
from typing import Any, Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..core.client import fetch_all_paginated_results, make_canvas_request
from ..core.quiz_question_schema import (
    REGRADABLE_TYPES,
    AnyQuestion,
    QuizQuestionInput,
    differences,
    formatting_changes,
    plain,
    sent_view,
    shows_something,
    stored_view,
    strings,
    to_canvas,
    unanswered_brackets,
    unescaped_code_error,
    visible,
    without_theme_files,
)
from ..core.untrusted_content import (
    FENCE_LEAK_ERROR,
    contains_fence_markers,
    fence_untrusted_inline,
    format_canvas_error,
)
from ..core.validation import numeric_id_error, validate_params
from ..core.write_confirmation import (
    ConfirmationGuard,
    preview_with_token,
    redeem_confirmation,
    unconfirmed_write_warning,
)
from ..core.write_failure import write_failure
from .quizzes import (
    STEM_PREVIEW_CHARS,
    _course_label,
    _has_submissions,
    _question_sha256,
    _resolve,
    _submissions_label,
    fence_exact,
    fetch_quiz,
    missing_quiz_error,
)

_UPDATE_QUESTION_GUARD = ConfirmationGuard(nothing_done="Nothing was changed.")
_DELETE_QUESTION_GUARD = ConfirmationGuard(nothing_done="Nothing was deleted.")

RegradeOption = Literal["no_regrade", "current_and_previous_correct", "current_correct_only", "full_credit"]

SAVE_WARNING = (
    "  ⚠️  The quiz is published, so students don't see this change yet. Open the quiz in Canvas and click Save."
)


def _input_error(question: AnyQuestion) -> str | None:
    if any(contains_fence_markers(text) for _, text in strings(question.model_dump())):
        return FENCE_LEAK_ERROR
    if error := unescaped_code_error(question):
        return error
    if not shows_something(question.question_text):
        return "❌ question_text shows nothing to students. Nothing was written."
    for answer in getattr(question, "answers", []):
        if getattr(answer, "html", None) and not shows_something(answer.html):
            return "❌ An answer's html shows nothing to students. For code, use text. Nothing was written."
    return None


def _stem(question: dict[str, Any]) -> str:
    stem = plain(question.get("question_text"))
    stem = stem[:STEM_PREVIEW_CHARS] + ("…" if len(stem) > STEM_PREVIEW_CHARS else "")
    return fence_exact(stem, "question text")


def _question_lines(question: dict[str, Any]) -> list[str]:
    answers = question.get("answers") or []
    return [
        f"  Question ID: {question.get('id')}",
        f"  Type: {question.get('question_type')}",
        f"  Points: {question.get('points_possible')}",
        f"  Answers: {len(answers)}",
        f"  Text: {_stem(question)}",
    ]


def _bracket_note(question: AnyQuestion) -> list[str]:
    names = unanswered_brackets(question)
    if not names:
        return []
    shown = ", ".join(f"[{n}]" for n in names)
    return [f"  Note: {shown} in the text has no answer, so Canvas shows it as plain text, not a blank."]


def _changed(new: dict[str, Any], old: dict[str, Any], new_raw: dict[str, Any], old_raw: dict[str, Any]) -> str:
    """Changed fields; those that read the same but differ in their HTML are marked."""
    fields = differences(new, old)
    subtle = [f"{f} (formatting or spacing only)" for f in formatting_changes(new_raw, old_raw) if f not in fields]
    return ", ".join(fields + subtle)


def _correct_ids(answers: list[dict[str, Any]], weight: str) -> set[Any]:
    return {a.get("id") for a in answers if float(a.get(weight) or 0) == 100}


def _regrade_note(option: str, sent: bool) -> str:
    notice = (
        "students who answered see that the quiz was regraded, and their past attempts show the new version"
    )
    if option != "no_regrade":
        return f"(runs when the quiz is saved in Canvas: scores change, and {notice})"
    if sent:
        return (
            "(keeps scores, and cancels a regrade chosen for this question since the last Save. After Save, "
            f"{notice})"
        )
    return (
        "(scores and past attempts stay as they are. A regrade chosen for this question since the last Save would "
        "still run; to cancel it, resend the question unchanged with no_regrade)"
    )


def _change_lines(current: dict[str, Any], payload: dict[str, Any]) -> list[str]:
    """What an update changes, for the preview: fields, correctness flips, removed answers."""
    lines = ["  Changes: " + (_changed(sent_view(payload), stored_view(current), payload, current) or "none")]
    sent = {a["id"]: a for a in payload["answers"] if "id" in a}
    for old in current.get("answers") or []:
        new = sent.get(old.get("id"))
        if new is None:
            lines.append(f"  ⚠️  Answer {old.get('id')} is removed; responses that chose it match no answer.")
        elif "answer_weight" in new and (old.get("weight") or 0) != new["answer_weight"]:
            lines.append(f"  Answer {old.get('id')} becomes {'correct' if new['answer_weight'] else 'incorrect'}.")
    return lines


def register_educator_quiz_question_tools(mcp: FastMCP) -> None:
    """Register Classic quiz question authoring tools (educator)."""

    async def fetch_question(course_id: str, quiz_id: str | int, question_id: str | int) -> dict[str, Any] | str:
        question = await make_canvas_request("get", f"/courses/{course_id}/quizzes/{quiz_id}/questions/{question_id}")
        if not isinstance(question, dict):
            return "Error fetching question: unexpected response from Canvas"
        if "error" in question:
            return f"Error fetching question {question_id}: {format_canvas_error(question['error'])}"
        cleaned: dict[str, Any] = without_theme_files(question)
        return cleaned

    async def list_questions(course_id: str, quiz_id: str | int) -> list[dict[str, Any]] | None:
        questions = await fetch_all_paginated_results(
            f"/courses/{course_id}/quizzes/{quiz_id}/questions", {"per_page": 100}
        )
        return [without_theme_files(q) for q in questions if isinstance(q, dict)] if isinstance(questions, list) else None

    async def open_quiz(
        course_identifier: str | int, quiz_id: str | int
    ) -> tuple[str, dict[str, Any], str | None]:
        """Resolve the course and an existing (not deleted) quiz for a write."""
        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return "", {}, error or "Error: course not found"
        quiz = await fetch_quiz(course_id, quiz_id)
        if isinstance(quiz, str):
            return "", {}, quiz
        if missing := await missing_quiz_error(course_id, quiz_id):
            return "", {}, missing
        return course_id, quiz, None

    async def confirm_stored(
        course_id: str, quiz_id: str | int, question_id: str | int, payload: dict[str, Any], what: str
    ) -> tuple[dict[str, Any], str | None]:
        """Read the question back; the second value is a warning when it doesn't match."""
        stored = await fetch_question(course_id, quiz_id, question_id)
        facts = {"Quiz ID": quiz_id, "Question ID": question_id}
        if isinstance(stored, str):
            return {}, unconfirmed_write_warning(
                what, {**facts, "Reason": stored},
                "Canvas accepted the request but the question could not be read back. Check it in Canvas before retrying.",
            )
        wrong = differences(sent_view(payload), stored_view(stored))
        if wrong:
            return stored, unconfirmed_write_warning(
                what, {**facts, "Stored differently than sent": ", ".join(wrong)},
                "The question exists, but Canvas changed these parts. Check them in Canvas before retrying.",
            )
        return stored, None

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=False))
    @validate_params
    async def create_quiz_question(
        course_identifier: str | int,
        quiz_id: str | int,
        question: QuizQuestionInput,
        allow_duplicate: bool = False,
    ) -> str:
        """Add one question to the end of a Classic quiz.

        Set question.question_type first; it decides the other fields:
        multiple_choice, true_false, multiple_answers, short_answer,
        fill_in_multiple_blanks, multiple_dropdowns, matching, numerical, essay,
        file_upload or text_only. Formula questions are not supported. For
        several questions call this once per question, in order. Not idempotent:
        it refuses a question whose type and text the quiz already has. On a
        published quiz, students see it only after Save in Canvas.

        question_text, html and all feedback are HTML: write code's < and > as
        &lt; and &gt; there, e.g. List&lt;String&gt;. An answer's text is plain
        text and needs no escaping; give a choice text or html, not both.
        Feedback is optional. Leave answer ids out when creating.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID
            question: The question, with its answers
            allow_duplicate: Add it even if the quiz has the same question already
        """
        if id_error := numeric_id_error(quiz_id=quiz_id):
            return id_error
        if error := _input_error(question):
            return error
        payload, error = to_canvas(question)
        if error:
            return error
        course_id, quiz, error = await open_quiz(course_identifier, quiz_id)
        if error:
            return error

        if not allow_duplicate:
            existing = await list_questions(course_id, quiz_id)
            if existing is None:
                return (
                    "❌ Could not check the quiz for the same question, so nothing was created. "
                    "Retry, or pass allow_duplicate=True to skip the check."
                )
            text = visible(payload["question_text"])
            for other in existing:
                if other.get("question_type") == payload["question_type"] and visible(other.get("question_text")) == text:
                    return (
                        f"❌ The quiz already has a question of this type with the same text (question ID {other.get('id')}). "
                        "Nothing was created. The answers were not compared: if yours is a different question, pass "
                        "allow_duplicate=True. To change the existing one, use update_quiz_question."
                    )

        response = await make_canvas_request(
            "post", f"/courses/{course_id}/quizzes/{quiz_id}/questions", data={"question": payload}
        )
        if not isinstance(response, dict) or "error" in response:
            return write_failure("creating question", "the new question", response, {"Quiz ID": quiz_id})
        question_id = response.get("id")
        if not question_id:
            return unconfirmed_write_warning(
                "the new question", {"Quiz ID": quiz_id},
                "Canvas answered without a question ID. List the quiz's questions before retrying.",
            )
        stored, warning = await confirm_stored(course_id, quiz_id, question_id, payload, "the new question")
        if warning:
            return warning
        lines = [
            f"✅ Added a question to quiz {fence_untrusted_inline(quiz.get('title'), 'quiz title')} "
            f"in {await _course_label(course_id, course_identifier)}.",
            *_question_lines(stored),
            *_bracket_note(question),
        ]
        if quiz.get("published"):
            lines.append(SAVE_WARNING)
            if _has_submissions(quiz) is not False:
                lines.append("  Students who already submitted took the quiz without this question.")
        lines.append("  Verified by reading the question back from Canvas.")
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    @validate_params
    async def update_quiz_question(
        course_identifier: str | int,
        quiz_id: str | int,
        question_id: str | int,
        question: QuizQuestionInput,
        regrade_option: RegradeOption | None = None,
        expect_question_sha256: str | None = None,
        confirmation_token: str | None = None,
    ) -> str:
        """Replace one Classic quiz question with the complete version you pass.

        Read it with get_quiz_question first and send the whole question,
        including every answer to keep: answers left out are deleted. Name and
        feedback are kept when omitted; "" clears them. Unchanged answers keep
        their IDs; when rewording an answer, pass its id so regrades still match.
        HTML and plain-text rules are as in create_quiz_question. The type can't
        change. If students may
        have submitted, this needs regrade_option and two calls (preview, then
        the token). On a published quiz, students see the change, and a regrade
        runs, only after Save in Canvas.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID
            question_id: Question ID (from list_quiz_questions)
            question: The complete new question
            regrade_option: Required once students may have submitted. no_regrade keeps scores; current_and_previous_correct credits the old and new correct answers; current_correct_only credits only the new one; full_credit gives everyone full points. Only no_regrade works outside multiple_choice, true_false and multiple_answers
            expect_question_sha256: question_sha256 when you read it; refuse if it changed
            confirmation_token: Token from the preview, when one was required
        """
        if id_error := numeric_id_error(quiz_id=quiz_id, question_id=question_id):
            return id_error
        if error := _input_error(question):
            return error
        course_id, quiz, error = await open_quiz(course_identifier, quiz_id)
        if error:
            return error
        current = await fetch_question(course_id, quiz_id, question_id)
        if isinstance(current, str):
            return current
        sha = _question_sha256(current)
        if expect_question_sha256 is not None and expect_question_sha256.strip().lower() != sha:
            return (
                "❌ The question changed since it was read. Nothing was written. "
                "Read it again (get_quiz_question), then retry."
            )
        if current.get("question_type") != f"{question.question_type}_question":
            return (
                f"❌ This is a {current.get('question_type')}, and its type can't be changed here. Nothing was "
                "written. Delete it and create a new question, or edit it in Canvas."
            )
        payload, error = to_canvas(question, current)
        if error:
            return error

        submissions = _has_submissions(quiz)
        if submissions is not False:
            if regrade_option is None:
                return (
                    "❌ Students may have already submitted this quiz. Ask the user how to treat their scores, "
                    "then pass regrade_option. Nothing was written."
                )
            if question.question_type in REGRADABLE_TYPES:
                # Any option, no_regrade included, makes Canvas run a regrade at
                # the next Save: scores stay, but students see a notice and their
                # attempts get the new question. So send no_regrade only when the
                # answer key changes, or to cancel an earlier choice (a resend
                # that changes nothing).
                if (
                    regrade_option != "no_regrade"
                    or _correct_ids(payload["answers"], "answer_weight") != _correct_ids(current.get("answers") or [], "weight")
                    or not _changed(sent_view(payload), stored_view(current), payload, current)
                ):
                    payload["regrade_option"] = regrade_option
            elif regrade_option != "no_regrade":
                return (
                    f"❌ Canvas can't regrade {question.question_type} questions. Pass "
                    "regrade_option='no_regrade' and adjust scores in SpeedGrader. Nothing was written."
                )
            fingerprint = _UPDATE_QUESTION_GUARD.fingerprint(
                "update_quiz_question", course_id, str(quiz_id), str(question_id), sha, str(submissions),
                json.dumps(payload, sort_keys=True), regrade_option,
            )
            if not confirmation_token:
                preview = "\n".join([
                    f"Would update this question in quiz {fence_untrusted_inline(quiz.get('title'), 'quiz title')}",
                    *_question_lines(current),
                    f"  Submissions: {_submissions_label(quiz)}",
                    *_change_lines(current, payload),
                    f"  Regrade: {regrade_option} {_regrade_note(regrade_option, 'regrade_option' in payload)}",
                ])
                return preview_with_token(
                    _UPDATE_QUESTION_GUARD, fingerprint, "update_quiz_question", preview, action="update"
                )
            if error := redeem_confirmation(_UPDATE_QUESTION_GUARD, confirmation_token, fingerprint):
                return error

        response = await make_canvas_request(
            "put", f"/courses/{course_id}/quizzes/{quiz_id}/questions/{question_id}", data={"question": payload}
        )
        if not isinstance(response, dict) or "error" in response:
            return write_failure(
                "updating question", "the question update", response, {"Quiz ID": quiz_id, "Question ID": question_id}
            )
        stored, warning = await confirm_stored(course_id, quiz_id, question_id, payload, "the question update")
        if warning:
            return warning
        changed = _changed(stored_view(stored), stored_view(current), stored, current)
        lines = [
            f"✅ Updated question {question_id} in quiz {fence_untrusted_inline(quiz.get('title'), 'quiz title')} "
            f"in {await _course_label(course_id, course_identifier)}.",
            *_question_lines(stored),
            f"  Changed: {changed or 'nothing (already as requested)'}",
            *_bracket_note(question),
            f"  question_sha256: {_question_sha256(stored)}",
        ]
        if quiz.get("published"):
            lines.append(SAVE_WARNING)
        if payload.get("regrade_option", "no_regrade") != "no_regrade":
            lines.append(
                f"  Regrade {regrade_option} is queued. Click Save in Canvas before changing any setting of this quiz "
                "or its assignment, dates included: a settings change drops the regrade."
            )
        lines.append("  Verified by reading the question back from Canvas.")
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    @validate_params
    async def delete_quiz_question_with_confirmation(
        course_identifier: str | int,
        quiz_id: str | int,
        question_id: str | int,
        confirmation_token: str | None = None,
    ) -> str:
        """Delete one Classic quiz question. Two-step: preview first, then confirm with the token.

        Treat it as permanent: this server can't restore a question. On a
        published quiz, students keep seeing it until Save in Canvas.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID
            question_id: Question ID (from list_quiz_questions)
            confirmation_token: Token from the preview call; omit to preview
        """
        if id_error := numeric_id_error(quiz_id=quiz_id, question_id=question_id):
            return id_error
        course_id, quiz, error = await open_quiz(course_identifier, quiz_id)
        if error:
            return error
        question = await fetch_question(course_id, quiz_id, question_id)
        if isinstance(question, str):
            return question

        shown_quiz = fence_untrusted_inline(quiz.get("title"), "quiz title")
        fingerprint = _DELETE_QUESTION_GUARD.fingerprint(
            "delete_quiz_question_with_confirmation", course_id, str(quiz_id), str(question_id),
            _question_sha256(question), str(_has_submissions(quiz)),
        )
        if not confirmation_token:
            lines = [
                f"Would delete this question from quiz {shown_quiz}",
                *_question_lines(question),
                f"  Submissions: {_submissions_label(quiz)}",
                "  Treat this as permanent: this server can't restore a question.",
            ]
            if _has_submissions(quiz) is not False:
                lines.append("  ⚠️  Students may have answered it. Their earned points and the quiz total can change.")
            return preview_with_token(
                _DELETE_QUESTION_GUARD, fingerprint, "delete_quiz_question_with_confirmation", "\n".join(lines)
            )
        if error := redeem_confirmation(_DELETE_QUESTION_GUARD, confirmation_token, fingerprint):
            return error

        response = await make_canvas_request(
            "delete", f"/courses/{course_id}/quizzes/{quiz_id}/questions/{question_id}"
        )
        if isinstance(response, dict) and "error" in response:
            return write_failure(
                f"deleting question {question_id}", "the question deletion", response,
                {"Quiz ID": quiz_id, "Question ID": question_id},
                maybe="It may have been deleted. List the quiz's questions before you retry.",
            )
        remaining = await list_questions(course_id, quiz_id)
        if remaining is None or any(str(q.get("id")) == str(int(question_id)) for q in remaining):
            return unconfirmed_write_warning(
                "the question deletion", {"Quiz ID": quiz_id, "Question ID": question_id},
                f"Canvas accepted the request but the question list "
                f"{'could not be read' if remaining is None else 'still shows it'}. Check the quiz in Canvas.",
            )
        lines = [f"✅ Deleted question {question_id} from quiz {shown_quiz}. {len(remaining)} question(s) left."]
        if quiz.get("published"):
            lines.append(SAVE_WARNING)
        lines.append("  Verified: the quiz no longer lists the question.")
        return "\n".join(lines)
