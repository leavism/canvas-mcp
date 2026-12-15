"""Educator tools for New Quizzes: read, create, change, publish and delete a quiz.

New Quizzes is a separate service behind ``/api/quiz/v1``. A quiz's ID there is
the ID of its Canvas assignment. Question tools are in ``new_quiz_questions.py``
and the question formats in ``core/new_quiz_schema.py``.

How it differs from Classic Quizzes, and what these tools do about it (from
Canvas's docs and other projects' reports, gathered 2026-12-14; creating,
changing and deleting were checked on a real Canvas on 2026-12-15, publishing
was not):

- There is no Save step: an edit to a published quiz reaches students at once.
  So content and settings change only while the quiz is unpublished.
- Deleting a New Quiz should be treated as permanent. Deleting shows a backup
  of the quiz first, and needs the quiz to be unpublished.
- Canvas learns about an attempt only when its score arrives, so "no
  submissions" never proves that no student is taking the quiz. Unpublishing
  says so and points to the Moderate page.
- The API ignores unknown fields without an error, and replaces
  ``multiple_attempts`` and ``result_view_settings`` whole. So these tools send
  complete objects and compare every setting before and after.
- A settings change can be partly saved even when Canvas answers with an error,
  so failures are read back too.
- The quiz's points are separate from its questions' points; Canvas scales.

No tool here reads submissions or student answers, and the access code is never
shown: results and backups only say whether one is set.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..core.client import fetch_all_paginated_results, make_canvas_request
from ..core.dates import format_date
from ..core.new_quiz_base import _dict
from ..core.new_quiz_blanks import shown_body, stored_blanks, stored_categories
from ..core.new_quiz_schema import (
    clean_html,
    clean_item,
    question_type,
    shown_id,
    stored_choices,
    stored_distractors,
    word_limits,
)
from ..core.quiz_question_schema import plain
from ..core.tool_results import FULL_CONTENT_TOOL_META
from ..core.untrusted_content import (
    fence_untrusted,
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
from ..core.write_failure import may_have_written, write_failure
from .new_quiz_settings import (
    _ALL_SHOWN,
    NewCalculator,
    NewScoringPolicy,
    Settings,
    StudentResults,
    _utc,
    code_in_force,
    code_problem,
    input_error,
    lost_dates,
    plan_settings,
    results_text,
    setting_text,
    settings_sha256,
    settings_view,
)
from .quizzes import STEM_PREVIEW_CHARS, _course_label, _resolve, fence_exact
from .student_quizzes import _is_new_quiz

_UPDATE_NEW_QUIZ_GUARD = ConfirmationGuard(nothing_done="Nothing was changed.")
_DELETE_NEW_QUIZ_GUARD = ConfirmationGuard(nothing_done="Nothing was deleted.")

MAX_BACKUP_CHARS = 100_000
FEATURE = "quizzes_next"

MODERATE_WARNING = (
    "Canvas can't show attempts in progress here, or scores that haven't reached it. Open the quiz's Moderate page "
    "in Canvas first and check that nobody has started."
)


def item_sha256(item: dict[str, Any]) -> str:
    """Hash of a cleaned question, without the timestamps Canvas may touch."""
    entry = {k: v for k, v in _dict(item.get("entry")).items() if k not in ("created_at", "updated_at")}
    kept = {k: item.get(k) for k in ("id", "position", "points_possible", "entry_type", "status")}
    return hashlib.sha256(json.dumps({**kept, "entry": entry}, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Reading from Canvas
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpenQuiz:
    """A New Quiz with its Canvas assignment, which holds what the quiz API leaves out."""

    course_id: str
    course: str
    quiz_id: str
    quiz: dict[str, Any]
    assignment: dict[str, Any]

    @property
    def title(self) -> str:
        return fence_untrusted_inline(self.quiz.get("title") or "", "quiz title")

    @property
    def published(self) -> bool:
        return bool(self.quiz.get("published") or self.assignment.get("published"))

    @property
    def submissions(self) -> bool | None:
        """True or False as far as Canvas knows; None when it doesn't say."""
        a = self.assignment
        if a.get("has_submitted_submissions") or a.get("graded_submissions_exist") or a.get("unpublishable") is False:
            return True
        return False if a.get("has_submitted_submissions") is False else None

    @property
    def submissions_text(self) -> str:
        return {True: "yes", False: "none that Canvas knows of", None: "unknown"}[self.submissions]


def _status(error: Any) -> int | None:
    match = re.match(r"HTTP error: (\d{3})(?!\d)", str(error))
    return int(match.group(1)) if match else None


async def new_quizzes_on(course_id: str) -> bool | None:
    """Whether New Quizzes is on in the course; None when that can't be read."""
    enabled = await make_canvas_request("get", f"/courses/{course_id}/features/enabled")
    return FEATURE in enabled if isinstance(enabled, list) else None


OFF_MESSAGE = (
    "❌ New Quizzes is turned off in this course. An instructor can turn it on in Canvas: Settings, Feature Options, "
    "New Quizzes. Nothing was written."
)


async def quiz_api_error(course_id: str, action: str, error: Any) -> str:
    """Explain a failed read; the quiz service's own answer rarely says why."""
    status = _status(error)
    message = f"Error {action}: {format_canvas_error(error)}"
    if status in (401, 403, 404) and await new_quizzes_on(course_id) is False:
        return OFF_MESSAGE
    if status == 401:
        message += (
            "\nIf other Canvas tools work, open any New Quiz once in Canvas in your browser, then retry: the quiz "
            "service may not know your account yet."
        )
    return message


async def fetch_new_quiz(course_id: str, quiz_id: str | int) -> dict[str, Any] | str:
    quiz = await make_canvas_request("get", f"/courses/{course_id}/quizzes/{quiz_id}", api_root="quiz")
    if not isinstance(quiz, dict):
        return "Error fetching the New Quiz: unexpected response from Canvas"
    if "error" in quiz:
        return await quiz_api_error(course_id, f"fetching New Quiz {quiz_id}", quiz["error"])
    if quiz.get("instructions"):
        quiz["instructions"] = clean_html(quiz["instructions"])
    return quiz


async def fetch_items(course_id: str, quiz_id: str | int) -> list[dict[str, Any]] | str:
    """The quiz's questions in quiz order, in one spelling, or an error."""
    items = await fetch_all_paginated_results(
        f"/courses/{course_id}/quizzes/{quiz_id}/items", {"per_page": 100}, api_root="quiz"
    )
    if not isinstance(items, list):
        return await quiz_api_error(
            course_id, "listing the quiz's questions", items.get("error") if isinstance(items, dict) else items
        )
    cleaned = [clean_item(i) for i in items if isinstance(i, dict)]
    if all(isinstance(i.get("position"), int) for i in cleaned):
        cleaned.sort(key=lambda i: i["position"])
    return cleaned


async def open_new_quiz(course_identifier: str | int, quiz_id: str | int) -> OpenQuiz | str:
    course_id, error = await _resolve(course_identifier)
    if course_id is None:
        return error or "Error: course not found"
    # Base dates, not the dates of one student or section (Canvas's default).
    assignment = await make_canvas_request(
        "get", f"/courses/{course_id}/assignments/{quiz_id}", params={"override_assignment_dates": "false"}
    )
    if not isinstance(assignment, dict) or "error" in assignment:
        detail = assignment.get("error") if isinstance(assignment, dict) else "unexpected response from Canvas"
        hint = (
            "\nA New Quiz's ID is its assignment ID (list_quizzes shows it). Classic quizzes have other IDs and tools."
            if _status(detail) == 404 else ""
        )
        return f"Error fetching New Quiz {quiz_id}: {format_canvas_error(detail)}{hint}"
    if not _is_new_quiz(assignment):
        return (
            f"❌ Assignment {quiz_id} is not a New Quiz. Use update_quiz and the other quiz tools for Classic quizzes, "
            "and update_assignment for assignments. Nothing was written."
        )
    quiz = await fetch_new_quiz(course_id, quiz_id)
    if isinstance(quiz, str):
        return quiz
    return OpenQuiz(course_id, await _course_label(course_id, course_identifier), str(int(quiz_id)), quiz, assignment)


async def reopen(opened: OpenQuiz) -> OpenQuiz | str:
    return await open_new_quiz(opened.course_id, opened.quiz_id)


def kind_refusal(opened: OpenQuiz) -> str | None:
    """Why these tools must not touch this quiz at all right now, or None."""
    state = opened.assignment.get("workflow_state")
    if state not in (None, "published", "unpublished"):
        return f"❌ Canvas is still preparing this quiz ({state}). Wait until it has finished. Nothing was written."
    kind = _dict(_dict(opened.assignment.get("settings")).get("new_quizzes")).get("type")
    if kind not in (None, "graded_quiz"):
        return f"❌ This is a {str(kind).replace('_', ' ')}. These tools only change graded quizzes. Nothing was written."
    return None


def write_refusal(opened: OpenQuiz) -> str | None:
    """Why this quiz's settings and questions must not be changed right now, or None."""
    if refusal := kind_refusal(opened):
        return refusal
    if opened.submissions:
        return (
            "❌ Students have already submitted this quiz, so these tools won't change it. Change it in Canvas. "
            "update_assignment can move its dates, but only Canvas can remove one. Nothing was written."
        )
    if opened.published:
        return (
            "❌ This quiz is published, and an edit would reach students at once. If nobody has started it, unpublish "
            "it first (update_new_quiz with published=False). update_assignment can move its dates, but only Canvas can "
            "remove one. Nothing was written."
        )
    return None


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def points_text(quiz: dict[str, Any], items: list[dict[str, Any]]) -> str:
    total = sum(float(i.get("points_possible") or 0) for i in items if i.get("entry_type") != "Stimulus")
    worth = quiz.get("points_possible")
    text = f"{total:g}"
    if any(i.get("entry_type") == "Bank" for i in items):
        return f"{text}, counting each item bank set once (the quiz is worth {worth})"
    if worth is None or float(worth) != total:
        return f"{text}, but the quiz is worth {worth}: Canvas scales each score to the quiz's points"
    return text


def quiz_lines(opened: OpenQuiz, items: list[dict[str, Any]] | None = None) -> list[str]:
    view, quiz = settings_view(opened.quiz), opened.quiz
    attempts = setting_text("allowed_attempts", view["allowed_attempts"])
    if view["scoring_policy"]:
        attempts += f" ({view['scoring_policy']})"
    on = [
        name.replace("_", " ") for name in ("shuffle_answers", "shuffle_questions", "one_question_at_a_time", "cant_go_back")
        if view[name]
    ]
    lines = [
        f"  Quiz ID: {opened.quiz_id} (also its assignment ID)",
        f"  Status: {'Published' if opened.published else 'Unpublished'}",
        f"  Points: {quiz.get('points_possible')}",
    ]
    if items is not None:
        count = sum(i.get("entry_type") != "Stimulus" for i in items)
        banks = " (each item bank set counted once)" if any(i.get("entry_type") == "Bank" for i in items) else ""
        lines += [f"  Questions: {count}{banks}", f"  Question points: {points_text(quiz, items)}"]
    lines += [
        f"  {label}: {format_date(quiz.get(field))}"
        for field, label in (("due_at", "Due"), ("unlock_at", "Available from"), ("lock_at", "Until"))
        if quiz.get(field) or field == "due_at"
    ]
    for field, label in (("due_at", "Due"), ("unlock_at", "Available from"), ("lock_at", "Until")):
        if field in opened.assignment and _utc(opened.assignment[field]) != _utc(quiz.get(field)):
            lines.append(
                f"  ⚠️  The quiz's assignment says {label}: {format_date(opened.assignment[field])}. Check the dates in Canvas."
            )
    if opened.assignment.get("has_overrides"):
        lines.append("  Some students or sections have their own dates.")
    if not view["settings returned by Canvas"]:
        return [*lines, "  ⚠️  Canvas doesn't return this quiz's other settings (time limit, attempts, access code, what "
                        "students see). Check them in Canvas."]
    lines += [
        f"  Time limit: {setting_text('time_limit', view['time_limit'])}",
        f"  Attempts: {attempts}",
        *([f"  Waiting time between attempts: {view['waiting time between attempts']} seconds"]
          if view["waiting time between attempts"] else []),
        f"  Options on: {', '.join(on) or 'none'}",
        f"  Calculator: {view['calculator']}",
        f"  Access code: {view['access_code']}",
        *(["  IP filter: on"] if view["IP filter"] else []),
        f"  Students see after submitting: {results_text(view['student_results'])}",
    ]
    return lines


def stem_preview(item: dict[str, Any]) -> str:
    entry = _dict(item.get("entry"))
    inner = _dict(entry.get("entry")) or entry  # an item bank question is one level down
    stem = plain(shown_body(inner) or inner.get("body") or inner.get("title"))
    return fence_exact(stem[:STEM_PREVIEW_CHARS] + ("…" if len(stem) > STEM_PREVIEW_CHARS else ""), "question text")


def item_line(number: int, item: dict[str, Any]) -> list[str]:
    locked = ", locked by Canvas" if item.get("status") == "immutable" else ""
    attached = f", under stimulus {item['stimulus_quiz_entry_id']}" if item.get("stimulus_quiz_entry_id") else ""
    drawn = ""
    if item.get("entry_type") == "Bank" and "sample_num" in _dict(item.get("properties")):
        number_drawn = item["properties"]["sample_num"]
        drawn = f", each student gets {number_drawn} question(s) from it" if number_drawn else ", every question in the bank"
    return [
        f"- {number}. Question {item.get('id')} "
        f"({question_type(item)}, {item.get('points_possible')} pts{drawn}{attached}{locked})",
        f"    Text: {stem_preview(item)}",
    ]


def stimulus_note(item: dict[str, Any]) -> list[str]:
    if not item.get("stimulus_quiz_entry_id"):
        return []
    return [
        f"  ⚠️  It belongs to stimulus {shown_id(item['stimulus_quiz_entry_id'])}. A new question made here can't be attached "
        "to it, so don't delete and re-add this one: change it in Canvas."
    ]


def locked_questions(items: list[dict[str, Any]]) -> int:
    """Questions Canvas has locked: a sign of student work that doesn't depend on scores reaching Canvas."""
    return sum(i.get("status") == "immutable" for i in items)


def question_detail(item: dict[str, Any], items: list[dict[str, Any]]) -> list[str]:
    """One question in full, in the terms save_new_quiz_question takes."""
    entry, kind = _dict(item.get("entry")), question_type(item)
    scoring, value = _dict(entry.get("scoring_data")), _dict(entry.get("scoring_data")).get("value")
    properties = _dict(entry.get("properties"))
    lines = [
        f"Question {item.get('id')}",
        f"  Type: {kind}",
        f"  Points: {item.get('points_possible')}",
        f"  Place: {items.index(item) + 1} of {len(items)}",
    ]
    if item.get("status") == "immutable":
        lines.append("  Locked by Canvas, usually because a student has answered it.")
    lines += stimulus_note(item)
    if entry.get("title"):
        lines.append(f"  Title: {fence_exact(entry['title'], 'question title')}")
    if entry.get("calculator_type") not in (None, "none"):
        lines.append(f"  Calculator: {entry['calculator_type']}")
    lines += ["  Question text (HTML):", fence_untrusted(shown_body(entry), "quiz question text")]
    for key, label in (("correct", "Feedback when correct"), ("incorrect", "Feedback when incorrect"),
                       ("neutral", "General feedback")):
        if text := _dict(entry.get("feedback")).get(key):
            lines.append(f"  {label} (HTML): {fence_exact(text, 'question feedback', is_html=True)}")

    if kind in ("multiple_choice", "multiple_answers"):
        correct = value if isinstance(value, list) else [value]
        shuffled = _dict(_dict(properties.get("shuffle_rules")).get("choices")).get("shuffled")
        lines.append(f"  Shuffle answers: {'yes' if shuffled else 'no'}")
        if kind == "multiple_answers":
            lines.append(f"  Partial credit: {'no' if entry.get('scoring_algorithm') == 'AllOrNothing' else 'yes'}")
        elif entry.get("scoring_algorithm") == "VaryPointsByAnswer":
            points = fence_untrusted(json.dumps(scoring.get("values")), "points per answer")
            lines.append(f"  Points differ per answer: {points}")
        choices = stored_choices(entry)
        lines.append(f"  Answers ({len(choices)}):")
        for choice in choices:
            lines += [
                f"    - id {shown_id(choice.get('id'))} ({'correct' if choice.get('id') in correct else 'incorrect'})",
                f"      HTML: {fence_exact(choice.get('item_body') or '', 'quiz answer', is_html=True)}",
            ]
            if text := _dict(entry.get("answer_feedback")).get(str(choice.get("id"))):
                lines.append(f"      Feedback (HTML): {fence_exact(text, 'answer feedback', is_html=True)}")
    elif kind == "true_false":
        lines.append(f"  Correct answer: {value if isinstance(value, bool) else fence_exact(value, 'quiz answer')}")
    elif kind == "matching":
        lines.append(f"  Partial credit: {'no' if entry.get('scoring_algorithm') == 'DeepEquals' else 'yes'}")
        questions = _dict(entry.get("interaction_data")).get("questions")
        for pair in questions if isinstance(questions, list) else []:
            if isinstance(pair, dict):
                lines += [
                    f"    - id {shown_id(pair.get('id'))}",
                    f"      left: {fence_exact(pair.get('item_body') or '', 'quiz match')}",
                    f"      right: {fence_exact(_dict(value).get(str(pair.get('id'))) or '', 'quiz match')}",
                ]
        if extra := stored_distractors(entry):
            lines.append("  Extra (distractor) options: " + fence_exact(compact_json(extra), "quiz distractors"))
    elif kind == "ordering":
        bodies = {str(c.get("id")): c.get("item_body") or "" for c in stored_choices(entry)}
        lines.append("  Correct order:")
        for choice_id in value if isinstance(value, list) else []:
            text = fence_exact(bodies.get(str(choice_id), ""), "quiz answer", is_html=True)
            lines += [f"    - id {shown_id(choice_id)}", f"      HTML: {text}"]
        if properties.get("include_labels"):
            lines += [
                f"  {name}: {fence_exact(properties[name], 'quiz label')}"
                for name in ("top_label", "bottom_label") if properties.get(name)
            ]
    elif kind == "essay":
        if limits := word_limits(entry):
            lines.append(f"  Word limit: {limits[0]} to {limits[1]}")
        if value:
            lines.append(f"  Grading notes: {fence_exact(value, 'grading notes')}")
    elif kind == "numerical":
        lines.append(f"  Accepted answers: {fence_untrusted(json.dumps(value), 'quiz answer')}")
    elif stored := stored_blanks(entry) if kind == "fill_in_the_blank" else stored_categories(entry):
        # In the form save_new_quiz_question takes, so it can be changed and sent back.
        lines += [f"  {name}: {fence_untrusted(compact_json(rows), 'quiz answer')}" for name, rows in stored.items()]
    else:
        lines += [
            "  These tools can't edit this question. As Canvas stores it:",
            fence_untrusted(
                json.dumps({"properties": item.get("properties"), "entry": entry}, ensure_ascii=False), "quiz question"),
        ]
    return lines


def item_backup(item: dict[str, Any]) -> dict[str, Any]:
    """A question without what Canvas makes up itself."""
    entry = {
        k: v for k, v in _dict(item.get("entry")).items()
        if k not in ("id", "created_at", "updated_at") and v not in (None, {}, "")
    }
    return {
        **{k: item.get(k) for k in ("entry_type", "position", "points_possible")},
        **{k: item[k] for k in ("properties", "stimulus_quiz_entry_id") if item.get(k)},
        "entry": entry,
    }


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def quiz_backup(opened: OpenQuiz, items: list[dict[str, Any]]) -> str:
    settings = {
        k: v for k, v in _dict(opened.quiz.get("quiz_settings")).items() if k != "student_access_code" and v is not None
    }
    quiz = {k: v for k, v in opened.quiz.items() if k not in ("id", "published", "quiz_settings") and v is not None}
    return compact_json({"quiz": {**quiz, "quiz_settings": settings}, "items": [item_backup(i) for i in items]})


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

PUBLISHED_NOTICE = "Canvas created it published, so it was unpublished at once. Students may have been notified."
STILL_PUBLISHED_NOTICE = (
    "Canvas created it PUBLISHED, and unpublishing it could not be confirmed. Unpublish it in Canvas now. Students may "
    "have been notified."
)


async def _set_published(course_id: str, quiz_id: str, published: bool) -> Any:
    # Through the assignment: the documented way, and the one other projects use.
    return await make_canvas_request(
        "put", f"/courses/{course_id}/assignments/{quiz_id}", data={"assignment": {"published": published}}
    )


def register_educator_new_quiz_tools(mcp: FastMCP) -> None:
    """Register New Quizzes tools that work on a whole quiz (educator)."""

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    @validate_params
    async def get_new_quiz(
        course_identifier: str | int, quiz_id: str | int, question_id: str | int | None = None
    ) -> str:
        """Read a New Quiz (educator): settings, dates, and its questions as a short list.

        Pass question_id for one question in full, with its answers, which are
        correct, and the IDs save_new_quiz_question needs. New Quizzes only;
        Classic quizzes have their own tools. Reads no student answers, and
        never shows the access code.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: The New Quiz's ID, which is its assignment ID (from list_quizzes)
            question_id: Show only this question, in full
        """
        if id_error := numeric_id_error(quiz_id=quiz_id, question_id=question_id):
            return id_error
        opened = await open_new_quiz(course_identifier, quiz_id)
        if isinstance(opened, str):
            return opened
        items = await fetch_items(opened.course_id, quiz_id)
        if isinstance(items, str):
            return items
        if question_id is not None:
            item = next((i for i in items if str(i.get("id")) == str(int(question_id))), None)
            if item is None:
                return f"Error: New Quiz {quiz_id} has no question with ID {question_id}."
            return "\n".join([*question_detail(item, items), f"  question_sha256: {item_sha256(item)}"])

        lines = [
            f"New Quiz {opened.title} in {opened.course}",
            *quiz_lines(opened, items),
            f"  Submissions: {opened.submissions_text}",
            f"  settings_sha256: {settings_sha256(opened.quiz)}",
        ]
        if opened.assignment.get("html_url"):
            lines.append(f"  URL: {opened.assignment['html_url']}")
        if opened.quiz.get("instructions"):
            lines += ["  Instructions (HTML):", fence_untrusted(opened.quiz["instructions"], "quiz instructions")]
        lines += ["", f"{len(items)} item(s):"]
        for number, item in enumerate(items, start=1):
            lines += item_line(number, item)
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=False))
    @validate_params
    async def create_new_quiz(
        course_identifier: str | int,
        title: str,
        points_possible: float,
        instructions: str | None = None,
        assignment_group_id: str | int | None = None,
        due_at: str | None = None,
        unlock_at: str | None = None,
        lock_at: str | None = None,
        time_limit: int | None = None,
        allowed_attempts: int | None = None,
        scoring_policy: NewScoringPolicy | None = None,
        shuffle_answers: bool | None = None,
        shuffle_questions: bool | None = None,
        one_question_at_a_time: bool | None = None,
        cant_go_back: bool | None = None,
        calculator: NewCalculator | None = None,
        access_code: str | None = None,
        student_results: StudentResults | Literal["all"] | None = None,
        allow_duplicate_title: bool = False,
    ) -> str:
        """Create a New Quiz (Canvas's newer quiz engine). Always unpublished; publish it later with update_new_quiz.

        Use create_quiz for a Classic quiz; ask which one if it isn't clear.
        Add questions with save_new_quiz_question. Not idempotent: it refuses a
        title another New Quiz has. The access code is never shown back. A date
        without a time zone is in the course's local time, and a date alone
        means 11:59 PM (12 AM for unlock_at).

        Args:
            course_identifier: Course code or Canvas ID
            title: Quiz title (1-255 characters)
            points_possible: What the quiz is worth in Grades, above 0. Question points are separate, and Canvas scales the score to this
            instructions: Instructions shown to students (HTML)
            assignment_group_id: Assignment group
            due_at: Due date, ISO 8601
            unlock_at: Available-from date, ISO 8601
            lock_at: Available-until date, ISO 8601. Attempts in progress are submitted then
            time_limit: Minutes, 1-1440; leave out for no limit
            allowed_attempts: -1 for unlimited, or 1-100 (default 1)
            scoring_policy: Which score counts, when more than one attempt (default keep_highest)
            shuffle_answers: Shuffle answer order for each student
            shuffle_questions: Shuffle question order for each student
            one_question_at_a_time: Show one question per page
            cant_go_back: Lock questions after answering (needs one_question_at_a_time)
            calculator: On-screen calculator for the whole quiz
            access_code: Code students must type to start the quiz
            student_results: What students see after submitting; default "all", correct answers included. Doesn't hide the score in Grades
            allow_duplicate_title: Create even if a New Quiz with this title exists
        """
        given = Settings(
            title=title, instructions=instructions, points_possible=points_possible,
            assignment_group_id=assignment_group_id, due_at=due_at, unlock_at=unlock_at, lock_at=lock_at,
            time_limit=time_limit, allowed_attempts=allowed_attempts, scoring_policy=scoring_policy,
            shuffle_answers=shuffle_answers, shuffle_questions=shuffle_questions,
            one_question_at_a_time=one_question_at_a_time, cant_go_back=cant_go_back, calculator=calculator,
            access_code=access_code, student_results=student_results,
        )
        if error := input_error(given, creating=True):
            return error
        payload, expected, error = plan_settings(given, None)
        if error:
            return error
        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return error or "Error: course not found"
        enabled = await new_quizzes_on(course_id)
        if not enabled:
            return OFF_MESSAGE if enabled is False else (
                "❌ Could not check that New Quizzes is on in this course. Nothing was created. Retry."
            )
        if not allow_duplicate_title:
            existing = await fetch_all_paginated_results(
                f"/courses/{course_id}/quizzes", {"per_page": 100}, api_root="quiz"
            )
            if not isinstance(existing, list):
                return (
                    "❌ Could not check the course for a New Quiz with this title, so nothing was created. Retry, or "
                    "pass allow_duplicate_title=True to skip the check."
                )
            wanted = title.strip().casefold()
            for other in existing:
                if isinstance(other, dict) and str(other.get("title") or "").strip().casefold() == wanted:
                    return (
                        f"❌ This course already has a New Quiz titled {fence_untrusted_inline(other['title'], 'quiz title')} "
                        f"(quiz ID {other.get('id')}). Nothing was created. Change that quiz, choose another title, or "
                        "pass allow_duplicate_title=True."
                    )

        path = f"/courses/{course_id}/quizzes"
        response = await make_canvas_request(
            "post", path, data={"quiz": {**payload, "published": False, "grading_type": "points"}}, api_root="quiz"
        )
        if not isinstance(response, dict) or "error" in response:
            return write_failure(
                "creating the New Quiz", "the new quiz", response, {"Course": course_id}, secrets=(access_code,),
                maybe="It may have been created. Check list_quizzes before you retry.",
            )
        quiz_id = response.get("id")
        if not quiz_id or numeric_id_error(quiz_id=quiz_id):
            return unconfirmed_write_warning(
                "the new quiz", {"Course": course_id},
                "Canvas answered without a quiz ID. Check list_quizzes before you retry.",
            )
        notice = None
        if response.get("published"):
            # The default isn't documented; a quiz with no questions must not stay visible.
            hidden = await _set_published(course_id, quiz_id, False)
            done = isinstance(hidden, dict) and hidden.get("published") is False
            notice = PUBLISHED_NOTICE if done else STILL_PUBLISHED_NOTICE
        created = await open_new_quiz(course_id, quiz_id)
        if isinstance(created, str):
            return unconfirmed_write_warning(
                "the new quiz",
                {"Course": course_id, "Quiz ID": quiz_id, "Reason": created.replace(" Nothing was written.", ""),
                 "Note": notice and f"⚠️ {notice}"},
                "Canvas created the quiz but it could not be read back. Check in Canvas that it is there and unpublished.",
            )
        again_needed = False
        if created.published:
            await _set_published(course_id, quiz_id, False)
            notice, again_needed = STILL_PUBLISHED_NOTICE, True
        if "assignment_group_id" in expected and settings_view(created.quiz)["assignment_group_id"] != expected["assignment_group_id"]:
            # Canvas has been seen to ignore the group on create but not on update.
            await make_canvas_request(
                "patch", f"{path}/{quiz_id}", data={"quiz": {"assignment_group_id": payload["assignment_group_id"]}},
                api_root="quiz",
            )
            again_needed = True
        if again_needed:
            again = await reopen(created)
            if isinstance(again, str):
                return unconfirmed_write_warning(
                    "the new quiz", {"Course": created.course, "Quiz ID": quiz_id, "Reason": again, "Note": notice},
                    "The quiz exists but could not be read again. Check in Canvas that it is unpublished.",
                )
            created = again
        if notice:
            notice = STILL_PUBLISHED_NOTICE if created.published else PUBLISHED_NOTICE
        stored = settings_view(created.quiz)
        wrong = [k for k, v in expected.items() if stored.get(k) != v]
        if "access_code" not in wrong:
            wrong += code_problem(given, created.quiz)
        if wrong or created.published:
            return unconfirmed_write_warning(
                "every setting of the new quiz",
                {"Course": created.course, "Quiz ID": quiz_id,
                 "Settings Canvas stored differently": ", ".join(wrong) or None,
                 "Status": "⚠️ PUBLISHED. Unpublish it in Canvas" if created.published else "Unpublished",
                 "Note": notice},
                "The quiz exists. Open it in Canvas and check those settings.",
            )
        return "\n".join([
            f"✅ Created New Quiz {created.title} in {created.course} (unpublished).",
            *quiz_lines(created),
            *([f"  ⚠️  {notice}"] if notice else []),
            *([f"  URL: {created.assignment['html_url']}"] if created.assignment.get("html_url") else []),
            "  Verified by reading the quiz back from Canvas. Students can't see it until it is published.",
            f"  To put it in a module, use add_module_item with item_type Assignment and content_id {quiz_id}.",
        ])

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    @validate_params
    async def update_new_quiz(
        course_identifier: str | int,
        quiz_id: str | int,
        title: str | None = None,
        points_possible: float | None = None,
        instructions: str | None = None,
        assignment_group_id: str | int | None = None,
        due_at: str | None = None,
        unlock_at: str | None = None,
        lock_at: str | None = None,
        time_limit: int | None = None,
        allowed_attempts: int | None = None,
        scoring_policy: NewScoringPolicy | None = None,
        shuffle_answers: bool | None = None,
        shuffle_questions: bool | None = None,
        one_question_at_a_time: bool | None = None,
        cant_go_back: bool | None = None,
        calculator: NewCalculator | None = None,
        access_code: str | None = None,
        student_results: StudentResults | Literal["all"] | None = None,
        published: bool | None = None,
        expect_settings_sha256: str | None = None,
        confirmation_token: str | None = None,
    ) -> str:
        """Change an unpublished New Quiz's settings, or publish or unpublish it.

        Settings: only the arguments you pass change, and only while the quiz
        is unpublished, because an edit to a published New Quiz reaches students
        at once. To move the dates of a published one, use update_assignment.

        Publishing: pass published alone. It takes two calls (preview, then the
        token). Publishing can notify students. Unpublishing is refused once
        students have submitted, and Canvas can't show attempts in progress, so
        ask the user to check the quiz's Moderate page first.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: The New Quiz's ID, which is its assignment ID
            title: New title
            points_possible: What the quiz is worth in Grades, above 0
            instructions: New instructions (HTML); replaces all of them
            assignment_group_id: Assignment group
            due_at: Due date, ISO 8601; empty string clears it
            unlock_at: Available-from date, ISO 8601; empty string clears it
            lock_at: Available-until date, ISO 8601; empty string clears it
            time_limit: Minutes, 1-1440; 0 removes the limit
            allowed_attempts: -1 for unlimited, or 1-100
            scoring_policy: Which score counts, when more than one attempt
            shuffle_answers: Shuffle answer order
            shuffle_questions: Shuffle question order
            one_question_at_a_time: Show one question per page
            cant_go_back: Lock questions after answering
            calculator: On-screen calculator for the whole quiz
            access_code: New access code; empty string removes it
            student_results: What students see after submitting; "all", or the parts to change
            published: True to publish, False to unpublish; pass it alone
            expect_settings_sha256: settings_sha256 when you read the quiz (get_new_quiz prints it); refuse if it changed
            confirmation_token: Token from the publish or unpublish preview
        """
        if id_error := numeric_id_error(quiz_id=quiz_id):
            return id_error
        given = Settings(
            title=title, instructions=instructions, points_possible=points_possible,
            assignment_group_id=assignment_group_id, due_at=due_at, unlock_at=unlock_at, lock_at=lock_at,
            time_limit=time_limit, allowed_attempts=allowed_attempts, scoring_policy=scoring_policy,
            shuffle_answers=shuffle_answers, shuffle_questions=shuffle_questions,
            one_question_at_a_time=one_question_at_a_time, cant_go_back=cant_go_back, calculator=calculator,
            access_code=access_code, student_results=student_results,
        )
        if published is not None and given.given():
            return (
                f"❌ Pass published on its own: change {', '.join(given.given())} first, then publish in a separate call. "
                "Nothing was written."
            )
        if published is None and not given.given():
            return "❌ No settings to change: pass at least one field. Nothing was written."
        if error := input_error(given, creating=False):
            return error
        opened = await open_new_quiz(course_identifier, quiz_id)
        if isinstance(opened, str):
            return opened
        sha = settings_sha256(opened.quiz)
        if expect_settings_sha256 is not None and expect_settings_sha256.strip().lower() != sha:
            return (
                "❌ The quiz's settings changed since they were read. Nothing was written. Read the quiz again "
                "(get_new_quiz), then retry."
            )
        if published is not None:
            return await change_published(opened, published, sha, confirmation_token)

        if refusal := write_refusal(opened):
            return refusal
        payload, expected, error = plan_settings(given, opened.quiz)
        if error:
            return error
        response = await make_canvas_request(
            "patch", f"/courses/{opened.course_id}/quizzes/{quiz_id}", data={"quiz": payload}, api_root="quiz"
        )
        failed = not isinstance(response, dict) or "error" in response
        before = settings_view(opened.quiz)
        facts = {"Course": opened.course, "Quiz ID": quiz_id}
        secrets = (access_code, _dict(opened.quiz.get("quiz_settings")).get("student_access_code"))
        after = await reopen(opened)
        if isinstance(after, str):
            if failed:
                return write_failure("updating the New Quiz", "the quiz update", response, facts, secrets=secrets) + (
                    "\n  The quiz could not be read back, so part of the change may have been saved. Check it in Canvas."
                )
            return unconfirmed_write_warning(
                "the quiz update", {**facts, "Reason": after},
                "Canvas accepted the change but the quiz could not be read back. Check it in Canvas.",
            )
        # Canvas has saved some fields while answering with an error, and
        # dropped others without one, so only the second read counts.
        stored = settings_view(after.quiz)
        wrong = [k for k, v in expected.items() if stored[k] != v]
        if "access_code" not in wrong:
            wrong += code_problem(given, after.quiz)
        changed = [k for k, v in stored.items() if v != before[k]]
        if "access_code" not in changed and code_in_force(opened.quiz) != code_in_force(after.quiz):
            changed.append("access_code")  # the view only says whether one is set
        side_effects = [k for k in changed if k not in expected]
        # settings_view compares what a reader sees; this catches bold, links' markup and spacing.
        html_before, html_after = opened.quiz.get("instructions") or "", after.quiz.get("instructions") or ""
        reformatted = "instructions" not in changed and html_before != html_after
        if failed and not changed and not reformatted and after.published == opened.published:
            return write_failure("updating the New Quiz", "the quiz update", response, facts, secrets=secrets)
        notes = lost_dates(before["student_results"], stored["student_results"])
        if (
            instructions and "instructions" not in wrong and html_before == html_after
            and clean_html(instructions) != html_after
        ):
            notes.append("  Canvas kept its own HTML for the instructions. It reads the same but is formatted differently from yours.")
        if before["student_results"] is None and stored["student_results"] and isinstance(student_results, StudentResults):
            notes.append("  Canvas had no result settings stored, so the parts you didn't pass are now shown to students.")
        if wrong or side_effects or after.published != opened.published:
            not_saved = {name.split(" (")[0] for name in wrong}
            return unconfirmed_write_warning(
                "the quiz update",
                {**facts,
                 "Not stored as sent": ", ".join(wrong) or None,
                 "Changed without being asked to": ", ".join(side_effects) or None,
                 "Saved": ", ".join([k for k in changed if k in expected and k not in not_saved]
                                    + ["instructions (formatting or spacing only)"] * reformatted) or None,
                 "Status": "⚠️ the quiz is now published" if after.published else None},
                "Open the quiz's settings in Canvas and check them before retrying.",
            ) + "\n".join(notes)
        names = [f"{k} → {setting_text(k, stored[k])}" if k not in ("title", "instructions") else k for k in changed]
        if reformatted:
            names.append("instructions (formatting or spacing only)")
        return "\n".join([
            f"✅ Updated New Quiz {after.title} in {after.course} (unpublished).",
            *quiz_lines(after),
            "  Changed: " + ("; ".join(names) or "nothing (already as requested)"),
            *notes,
            *(["  Hiding results doesn't hide the score in Grades. For that, set the assignment's grade posting to "
               "manual in Canvas."] if "student_results" in changed and stored["student_results"] != _ALL_SHOWN else []),
            f"  settings_sha256: {settings_sha256(after.quiz)}",
            "  Verified by reading the quiz back from Canvas" + (
                "; no other setting changed." if stored["settings returned by Canvas"] else "."),
        ])

    async def change_published(opened: OpenQuiz, published: bool, sha: str, token: str | None) -> str:
        """Publish or unpublish, as its own two-step change."""
        word = "publish" if published else "unpublish"
        if bool(opened.quiz.get("published")) is published and bool(opened.assignment.get("published")) is published:
            return f"New Quiz {opened.title} is already {word}ed. Nothing was written."
        if refusal := kind_refusal(opened):
            return refusal
        if not published and opened.submissions:
            return (
                "❌ Canvas doesn't allow unpublishing a quiz that students have submitted. Nothing was written. To stop "
                "new attempts, set lock_at with update_assignment; that also submits attempts in progress."
            )
        items = await fetch_items(opened.course_id, opened.quiz_id)
        if isinstance(items, str):
            return items
        if published and not float(opened.quiz.get("points_possible") or 0) > 0:
            return (
                "❌ The quiz is worth no points, so every score would count as 0. Set points_possible first. Nothing was "
                "written."
            )
        fingerprint = _UPDATE_NEW_QUIZ_GUARD.fingerprint(
            "update_new_quiz", opened.course_id, opened.quiz_id, word, sha, str(opened.submissions),
            *(item_sha256(i) for i in items),
        )
        if not token:
            preview = [
                f"Would {word} New Quiz {opened.title} in {opened.course}",
                *quiz_lines(opened, items),
                f"  Submissions: {opened.submissions_text}",
            ]
            if published:
                if not items:
                    preview.append("  ⚠️  The quiz has no questions.")
                preview += [
                    "  Students can see it at once, within its dates. Canvas may also send its 'Assignment Created' "
                    "notification.",
                    "  After that, these tools won't change its questions or settings until it is unpublished.",
                ]
            else:
                if locked := locked_questions(items):
                    preview.append(
                        f"  ⚠️  Canvas has locked {locked} question(s), usually because a student has answered them."
                    )
                preview.append(f"  ⚠️  {MODERATE_WARNING}")
            return preview_with_token(
                _UPDATE_NEW_QUIZ_GUARD, fingerprint, "update_new_quiz", "\n".join(preview), action=word
            )
        if error := redeem_confirmation(_UPDATE_NEW_QUIZ_GUARD, token, fingerprint):
            return error
        response = await _set_published(opened.course_id, opened.quiz_id, published)
        failed = not isinstance(response, dict) or "error" in response
        facts = {"Course": opened.course, "Quiz ID": opened.quiz_id}
        after = await reopen(opened)
        if isinstance(after, str):
            if failed:
                return write_failure(f"{word}ing the New Quiz", f"the {word} request", response, facts) + (
                    "\n  The quiz could not be read back. Check in Canvas whether it is published."
                )
            return unconfirmed_write_warning(
                f"the {word} request", {**facts, "Reason": after},
                "Canvas accepted it but the quiz could not be read back. Check its status in Canvas.",
            )
        states = {"quiz": bool(after.quiz.get("published")), "assignment": bool(after.assignment.get("published"))}
        if set(states.values()) != {published}:
            if failed and published not in states.values():
                return write_failure(f"{word}ing the New Quiz", f"the {word} request", response, facts)
            return unconfirmed_write_warning(
                f"the {word} request",
                {**facts, **{f"Canvas's {k} record says": "published" if v else "unpublished" for k, v in states.items()}},
                "Open the quiz in Canvas and check its status.",
            )
        lines = [f"✅ {word.capitalize()}ed New Quiz {after.title} in {after.course}.", *quiz_lines(after, items)]
        if published:
            lines.append("  Students can now see the quiz, within its dates. Canvas may also have notified them.")
        elif locked := locked_questions(items):
            lines.append(
                f"  Students can't see it. Canvas has locked {locked} question(s), usually because a student has answered "
                "them, so those can't be changed. Check the Moderate page before you change anything else."
            )
        else:
            lines.append("  Students can't see it. Its questions and settings can be changed again.")
        return "\n".join([*lines, "  Verified by reading the quiz and its assignment back from Canvas."])

    @mcp.tool(
        annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True), meta=FULL_CONTENT_TOOL_META
    )
    @validate_params
    async def delete_new_quiz(
        course_identifier: str | int,
        quiz_id: str | int,
        require_title_match: str | None = None,
        confirmation_token: str | None = None,
    ) -> str:
        """Delete a New Quiz for good. Two-step: preview first, then confirm with the token.

        Unlike a Classic quiz, treat it as permanent. Only unpublished quizzes
        without submissions. The preview includes a JSON backup of the settings
        and questions, without the access code: give it to the user to keep.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: The New Quiz's ID, which is its assignment ID
            require_title_match: Only delete if the quiz title is exactly this
            confirmation_token: Token from the preview call; omit to preview
        """
        if id_error := numeric_id_error(quiz_id=quiz_id):
            return id_error
        opened = await open_new_quiz(course_identifier, quiz_id)
        if isinstance(opened, str):
            return opened
        if require_title_match is not None and opened.quiz.get("title") != require_title_match:
            return (
                "❌ Title mismatch — deletion aborted.\n\n"
                f"  Expected: {require_title_match}\n"
                f"  Actual:   {opened.title}"
            )
        if refusal := kind_refusal(opened):
            return refusal
        if opened.submissions:
            return (
                "❌ Students have submitted this quiz. Deleting it would remove their work for good, so this tool won't. "
                "Delete it in Canvas if you are sure. Nothing was deleted."
            )
        if opened.published:
            return (
                "❌ This quiz is published, so a student may be taking it. Unpublish it first (update_new_quiz with "
                "published=False). Nothing was deleted."
            )
        items = await fetch_items(opened.course_id, quiz_id)
        if isinstance(items, str):
            return f"{items}\nWithout its questions there is no backup, so nothing was deleted."
        if locked := locked_questions(items):
            return (
                f"❌ Canvas has locked {locked} question(s) in this quiz, usually because a student has answered them, even "
                "if it shows no submissions. Check the quiz's Moderate page. Delete it in Canvas if you are sure. Nothing "
                "was deleted."
            )
        backup = quiz_backup(opened, items)
        too_big = len(backup) > MAX_BACKUP_CHARS
        fingerprint = _DELETE_NEW_QUIZ_GUARD.fingerprint(
            "delete_new_quiz", opened.course_id, opened.quiz_id, settings_sha256(opened.quiz),
            str(opened.submissions), *(item_sha256(i) for i in items),
        )
        if not confirmation_token:
            lines = [
                f"Would delete New Quiz {opened.title} from course {opened.course}",
                *quiz_lines(opened, items),
                f"  Submissions: {opened.submissions_text}",
                f"  ⚠️  Treat this as permanent: Canvas may not be able to restore a New Quiz. {MODERATE_WARNING}",
            ]
            if any(i.get("entry_type") != "Item" for i in items):
                lines.append("  ⚠️  Its stimuli and item bank questions can't be rebuilt from the backup by these tools.")
            if too_big:
                lines.append(
                    f"  ⚠️  The quiz is too big to show a backup here ({len(backup):,} characters). Export the quiz in "
                    "Canvas first if the user may want it back."
                )
            else:
                lines += ["  Backup:", fence_untrusted(backup, "quiz backup")]
            return preview_with_token(
                _DELETE_NEW_QUIZ_GUARD, fingerprint, "delete_new_quiz", "\n".join(lines)
            )
        if error := redeem_confirmation(_DELETE_NEW_QUIZ_GUARD, confirmation_token, fingerprint):
            return error

        # Through the assignment, as Canvas's own Delete button does. The quiz
        # API's delete answered 502 and did nothing (checked live 2026-12-15).
        response = await make_canvas_request("delete", f"/courses/{opened.course_id}/assignments/{quiz_id}")
        failed = isinstance(response, dict) and "error" in response
        facts = {"Course": opened.course, "Quiz ID": quiz_id}
        if failed and not may_have_written(response):
            return write_failure(f"deleting New Quiz {opened.title}", "the quiz deletion", response, facts)
        # A 404 can also mean New Quizzes is off, so ask the list, which must work.
        left = await fetch_all_paginated_results(
            f"/courses/{opened.course_id}/quizzes", {"per_page": 100}, api_root="quiz"
        )
        listed = any(isinstance(q, dict) and str(q.get("id")) == opened.quiz_id for q in left) if isinstance(left, list) else None
        assignment = await make_canvas_request("get", f"/courses/{opened.course_id}/assignments/{quiz_id}")
        gone = isinstance(assignment, dict) and (
            _status(assignment.get("error")) == 404 or assignment.get("workflow_state") == "deleted"
        )
        if listed is not False or not gone:
            where = {None: "The quiz list could not be read", True: "The quiz list still shows it"}
            unread = not isinstance(assignment, dict) or "error" in assignment
            return unconfirmed_write_warning(
                "the quiz deletion",
                {**facts, "Reason": where.get(
                    listed, "Its assignment could not be checked" if unread else "Its assignment is still in the course")},
                "Check the course's quizzes and assignments in Canvas.",
            )
        return "\n".join([
            f"✅ Deleted New Quiz {opened.title} from {opened.course}.",
            f"  Quiz ID: {quiz_id}",
            *([] if too_big else ["  The backup is in the preview above."]),
            "  Verified: the course no longer lists the quiz or its assignment.",
        ])
