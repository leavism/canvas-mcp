"""Educator tools for authoring Canvas Classic Quizzes.

Classic Quizzes
only (``/api/v1/courses/:id/quizzes``); New Quizzes live behind
``/api/quiz/v1`` and are out of scope here.

Canvas behaviours these tools are built around (from the Quizzes API docs and
the canvas-lms source):

- Students take a published quiz from a snapshot (``quiz_data``) that Canvas
  rebuilds only when the quiz moves INTO the published state. Settings saved
  through the API apply at once; question edits to a published quiz do not
  reach students until the quiz is saved in Canvas.
- The quiz record has no ``updated_at`` and no flag for unsaved question edits
  (checked live 2026-12-14), so drift is detected with a hash of the settings
  (``settings_sha256``) and the snapshot rule is stated, not detected.
- ``unpublishable`` is false once students have submitted. Canvas then refuses
  to unpublish.
- Changing a graded quiz (``assignment`` / ``graded_survey``) to
  ``practice_quiz`` or ``survey`` soft-deletes its linked assignment and
  destroys that assignment's gradebook submissions.
- Deleting a quiz is a soft delete (restorable from the course's
  ``/undelete`` page in Canvas); the linked assignment goes with it. Canvas
  still answers GET for a deleted quiz, with nothing marking it deleted
  (checked live 2026-12-14), so only the course's quiz list shows whether a
  quiz still exists.
- Publishing a graded quiz can send students Canvas's "Assignment Created"
  notification. ``notify_of_update`` is documented, but Canvas's public code
  drops it, so these tools can't prevent that. Other edits send none there.

No tool here reads quiz submissions or student answers, and the quiz access
code is never echoed back: results only say whether one is set.
"""

import hashlib
import json
import re
from typing import Any, Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..core.cache import get_course_code, resolve_numeric_course_id
from ..core.client import fetch_all_paginated_results, make_canvas_request
from ..core.dates import format_date, parse_date, parse_local_date
from ..core.html import strip_html_tags
from ..core.quiz_question_schema import html_problem, visible
from ..core.untrusted_content import (
    FENCE_LEAK_ERROR,
    contains_fence_markers,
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
from ..core.write_outcome import NO_WRITE_STATUSES, RequestFailure, WriteOutcome

_DELETE_QUIZ_GUARD = ConfirmationGuard(nothing_done="Nothing was deleted.")
_UPDATE_QUIZ_GUARD = ConfirmationGuard(nothing_done="Nothing was changed.")

QuizType = Literal["assignment", "practice_quiz", "graded_survey", "survey"]
HideResults = Literal["never", "always", "until_after_last_attempt"]
ScoringPolicy = Literal["keep_highest", "keep_latest"]

GRADED_QUIZ_TYPES = frozenset({"assignment", "graded_survey"})
UNGRADED_QUIZ_TYPES = frozenset({"practice_quiz", "survey"})

MAX_TITLE_CHARS = 255
MAX_HTML_CHARS = 65_536
MAX_ACCESS_CODE_CHARS = 255
MAX_TIME_LIMIT_MINUTES = 1440
MAX_ALLOWED_ATTEMPTS = 100
STEM_PREVIEW_CHARS = 120

# Settings whose change on a quiz students have taken alters what they were
# promised about seeing results, so it goes through a preview first.
RESULT_VISIBILITY_FIELDS = ("hide_results", "show_correct_answers")

DATE_FIELDS = ("due_at", "unlock_at", "lock_at")

# What settings_sha256 covers. The access code goes in only as set/not set: a
# plain hash of a short code could be guessed back.
SETTINGS_FIELDS = (
    "title", "description", "quiz_type", "assignment_group_id", "time_limit", "shuffle_answers",
    "hide_results", "show_correct_answers", "allowed_attempts", "scoring_policy",
    "one_question_at_a_time", "cant_go_back", *DATE_FIELDS, "published", "question_count",
    "points_possible",
)

SNAPSHOT_RULE = (
    "Question edits made while a quiz is published don't reach students until you open it in "
    "Canvas and click Save. Canvas's API doesn't say whether any are waiting."
)


def _secret_free_value(field: str, value: Any) -> str:
    if field == "access_code":
        return "removed" if value in ("", None) else "set"
    if value is None:
        return "none"
    return str(value)


def _rejection_reason(error: str, secrets: tuple[str | None, ...]) -> str | None:
    """Canvas's own explanation of a refused write, fenced and without secrets."""
    match = re.match(r"HTTP error: (?:400|409|422), (?:Details|Text): (.*)", error, re.DOTALL)
    if not match:
        return None
    reason = match.group(1)
    for secret in filter(None, secrets):
        for form in {secret, repr(secret)[1:-1], json.dumps(secret)[1:-1]}:
            reason = reason.replace(form, "[access code]")
    return fence_untrusted_inline(" ".join(reason.split())[:300], "Canvas error")


def write_failure(
    action: str, what: str, response: Any, facts: dict[str, Any], secrets: tuple[str | None, ...] = ()
) -> str:
    """Report a failed write: refused with Canvas's reason, or possibly saved.

    A timeout or a 5xx doesn't show that nothing happened, and repeating a
    create after one can make a duplicate.
    """
    error = str(response.get("error")) if isinstance(response, dict) else "unexpected response from Canvas"
    status = re.match(r"HTTP error: (\d{3})(?!\d)", error)
    if isinstance(response, RequestFailure):
        refused = response.outcome is not WriteOutcome.MAY_HAVE_WRITTEN
    else:
        refused = bool(status and int(status.group(1)) in NO_WRITE_STATUSES)
    if refused:
        reason = _rejection_reason(error, secrets)
        return f"Error {action}: {format_canvas_error(error)}" + (f"\n  Reason: {reason}" if reason else "")
    return unconfirmed_write_warning(
        what, {**facts, "Reason": status.group(0) if status else "no usable answer from Canvas"},
        "It may have been saved. Read the quiz or its list again before you retry.",
    )


def _has_submissions(quiz: dict[str, Any]) -> bool | None:
    """True/False from Canvas's ``unpublishable`` flag; None when unknown."""
    unpublishable = quiz.get("unpublishable")
    if unpublishable is False:
        return True
    if unpublishable is True:
        return False
    return None


def _submissions_label(quiz: dict[str, Any]) -> str:
    state = _has_submissions(quiz)
    if state is None:
        return "unknown (treated as yes)"
    return "yes" if state else "none"


def _settings_sha256(quiz: dict[str, Any]) -> str:
    """Hash of the quiz's settings, so an edit can be refused if they changed."""
    settings = {field: quiz.get(field) for field in SETTINGS_FIELDS}
    settings["access_code_set"] = _access_code_label(quiz) == "set"
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def _access_code_label(quiz: dict[str, Any]) -> str:
    return "set" if quiz.get("access_code") or quiz.get("has_access_code") else "not set"


def _validate_text(value: str | None, field: str, limit: int, allow_empty: bool = False) -> str | None:
    if value is None:
        return None
    if not value.strip() and not allow_empty:
        return f"❌ {field} cannot be empty. Nothing was written."
    if len(value) > limit:
        return f"❌ {field} is {len(value)} characters; the limit is {limit}. Nothing was written."
    if contains_fence_markers(value):
        return FENCE_LEAK_ERROR
    return None


def _validate_access_code(value: str | None, allow_remove: bool) -> str | None:
    if value is None:
        return None
    if value == "":
        if allow_remove:
            return None
        return "❌ access_code cannot be empty when creating a quiz; leave it out for no code. Nothing was written."
    if value != value.strip():
        return "❌ access_code cannot start or end with whitespace. Nothing was written."
    if len(value) > MAX_ACCESS_CODE_CHARS:
        return f"❌ access_code is longer than {MAX_ACCESS_CODE_CHARS} characters. Nothing was written."
    if not value.isprintable():
        return "❌ access_code may only contain printable characters. Nothing was written."
    if contains_fence_markers(value):
        return FENCE_LEAK_ERROR
    return None


def _quiz_settings(
    *,
    title: str | None,
    description: str | None,
    quiz_type: str | None,
    assignment_group_id: str | int | None,
    time_limit: int | None,
    shuffle_answers: bool | None,
    hide_results: str | None,
    show_correct_answers: bool | None,
    allowed_attempts: int | None,
    scoring_policy: str | None,
    one_question_at_a_time: bool | None,
    cant_go_back: bool | None,
    due_at: str | None,
    unlock_at: str | None,
    lock_at: str | None,
    access_code: str | None,
    creating: bool,
) -> tuple[dict[str, Any], str | None]:
    """Validate the caller's settings and map them to Canvas ``quiz[...]`` fields.

    Only arguments that were supplied appear in the result. On update an empty
    string clears a date or removes the access code, and ``time_limit=0``
    removes the time limit.
    """
    for error in (
        _validate_text(title, "title", MAX_TITLE_CHARS),
        _validate_text(description, "description", MAX_HTML_CHARS, allow_empty=True),
        _validate_access_code(access_code, allow_remove=not creating),
        numeric_id_error(assignment_group_id=assignment_group_id),
    ):
        if error:
            return {}, error

    if description and (problem := html_problem(description)):
        return {}, f"❌ description {problem} Nothing was written."

    fields: dict[str, Any] = {}
    if title is not None:
        fields["title"] = title
    if description is not None:
        fields["description"] = description
    if quiz_type is not None:
        fields["quiz_type"] = quiz_type
    if assignment_group_id is not None:
        if quiz_type is not None and quiz_type not in GRADED_QUIZ_TYPES:
            return {}, (
                "❌ assignment_group_id only applies to graded quizzes "
                "(quiz_type assignment or graded_survey). Nothing was written."
            )
        fields["assignment_group_id"] = int(str(assignment_group_id))
    if time_limit is not None:
        if time_limit == 0:
            fields["time_limit"] = None
        elif 1 <= time_limit <= MAX_TIME_LIMIT_MINUTES:
            fields["time_limit"] = time_limit
        else:
            return {}, (
                f"❌ time_limit must be 1 to {MAX_TIME_LIMIT_MINUTES} minutes, or 0 for no limit. "
                "Nothing was written."
            )
    if allowed_attempts is not None:
        if allowed_attempts != -1 and not 1 <= allowed_attempts <= MAX_ALLOWED_ATTEMPTS:
            return {}, (
                f"❌ allowed_attempts must be -1 (unlimited) or 1 to {MAX_ALLOWED_ATTEMPTS}. "
                "Nothing was written."
            )
        fields["allowed_attempts"] = allowed_attempts
    if scoring_policy is not None:
        fields["scoring_policy"] = scoring_policy
    if hide_results is not None:
        fields["hide_results"] = None if hide_results == "never" else hide_results
    for name, value in (
        ("shuffle_answers", shuffle_answers),
        ("show_correct_answers", show_correct_answers),
        ("one_question_at_a_time", one_question_at_a_time),
        ("cant_go_back", cant_go_back),
    ):
        if value is not None:
            fields[name] = value
    if cant_go_back and (one_question_at_a_time is False or (creating and not one_question_at_a_time)):
        return {}, (
            "❌ cant_go_back requires one_question_at_a_time=True (Canvas drops it otherwise). "
            "Nothing was written."
        )
    for date_field, date_value in (("due_at", due_at), ("unlock_at", unlock_at), ("lock_at", lock_at)):
        if date_value is None:
            continue
        if date_value == "" and not creating:
            fields[date_field] = None
            continue
        parsed = parse_local_date(date_value, end_of_day=date_field != "unlock_at")
        if parsed is None:
            return {}, (
                f"❌ Invalid date for {date_field}: use ISO 8601, e.g. '2026-12-20T23:59:00-08:00', or "
                f"'2026-12-20' for the whole day{', or an empty string to clear it' if not creating else ''}. "
                "Nothing was written."
            )
        fields[date_field] = parsed.isoformat()
    if access_code is not None:
        fields["access_code"] = access_code or None
    return fields, None


def _same(field: str, sent: Any, got: Any) -> bool:
    """Whether Canvas stored the value that was sent, compared per field type."""
    if isinstance(sent, bool):
        return sent == bool(got)
    if sent is None:
        return got in (None, "")
    if field in DATE_FIELDS:
        return got is not None and parse_date(str(sent)) == parse_date(str(got))
    if field == "access_code":
        return (sent or None) == (got or None)
    if field in ("title", "description"):
        if field == "description":
            # Canvas rewrites HTML on save, so compare what a reader sees.
            return visible(sent) == visible(got)
        return (sent or "").strip() == (got or "").strip()
    if field == "assignment_group_id" and sent is not None and got is not None:
        return str(sent) == str(got)
    return bool(sent == got)


def _mismatched(fields: dict[str, Any], stored: dict[str, Any]) -> list[str]:
    mismatched = []
    for field, sent in fields.items():
        if field == "access_code" and "access_code" not in stored:
            # If Canvas only reports whether a code exists, check that much.
            if bool(sent) != bool(stored.get("has_access_code")):
                mismatched.append(field)
        elif not _same(field, sent, stored.get(field)):
            mismatched.append(field)
    return mismatched


def _fingerprint_value(field: str, value: Any) -> str:
    if field == "access_code" and value:
        return "sha256:" + hashlib.sha256(str(value).encode()).hexdigest()
    return json.dumps(value, sort_keys=True, default=str)


def _question_sha256(question: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(question, sort_keys=True, default=str).encode()).hexdigest()


async def _resolve(course_identifier: str | int) -> tuple[str | None, str | None]:
    course_id, error = await resolve_numeric_course_id(course_identifier)
    if error or course_id is None:
        return None, f"Error: {error or 'course not found'}"
    return course_id, None


async def _course_label(course_id: str, course_identifier: str | int) -> str:
    return await get_course_code(course_id) or str(course_identifier)


def _quiz_summary(quiz: dict[str, Any]) -> list[str]:
    points = quiz.get("points_possible")
    return [
        f"  Quiz ID: {quiz.get('id')}",
        f"  Type: {quiz.get('quiz_type', 'unknown')}",
        f"  Status: {'Published' if quiz.get('published') else 'Unpublished'}",
        f"  Questions: {quiz.get('question_count', 'unknown')}",
        f"  Points: {points if points is not None else 'unknown'}",
        f"  Due: {format_date(quiz.get('due_at'))}",
        *(f"  {label}: {format_date(quiz[key])}" for key, label in (
            ("unlock_at", "Available from"), ("lock_at", "Until")) if quiz.get(key)),
        f"  Access code: {_access_code_label(quiz)}",
    ]


def _answer_lines(answer: dict[str, Any]) -> list[str]:
    weight = answer.get("weight", answer.get("answer_weight"))
    correct = "correct" if weight not in (None, 0, 0.0) else "incorrect"
    # Matching pairs carry no weight: every pair is the right one.
    head = f"    - Answer {answer.get('id')}" + (f" ({correct}, weight {weight})" if weight is not None else "")
    lines = [head]
    text = answer.get("text") or answer.get("answer_text")
    html = answer.get("html") or answer.get("answer_html")
    if html:
        lines.append(f"      HTML: {fence_untrusted_inline(html, 'quiz answer')}")
    elif text not in (None, ""):
        lines.append(f"      Text: {fence_untrusted_inline(text, 'quiz answer')}")
    for key in ("blank_id", "match_id", "numerical_answer_type"):
        if answer.get(key) not in (None, ""):
            lines.append(f"      {key}: {fence_untrusted_inline(answer[key], 'quiz answer field')}")
    for key in ("left", "right"):
        if answer.get(key) not in (None, ""):
            lines.append(f"      Match {key}: {fence_untrusted_inline(answer[key], 'quiz match')}")
    for key in ("exact", "margin", "start", "end", "approximate", "precision"):
        if answer.get(key) is not None:
            lines.append(f"      {key}: {answer[key]}")
    for key in ("comments", "comments_html"):
        if answer.get(key):
            lines.append(f"      Feedback: {fence_untrusted_inline(answer[key], 'answer feedback')}")
    return lines


async def fetch_quiz(course_id: str, quiz_id: str | int) -> dict[str, Any] | str:
    quiz = await make_canvas_request("get", f"/courses/{course_id}/quizzes/{quiz_id}")
    if not isinstance(quiz, dict):
        return "Error fetching quiz: unexpected response from Canvas"
    if "error" in quiz:
        return f"Error fetching quiz {quiz_id}: {format_canvas_error(quiz['error'])}"
    return quiz


async def quiz_is_listed(course_id: str, quiz_id: str | int) -> bool | None:
    """Whether the course still lists the quiz; None when the list failed."""
    listed = await fetch_all_paginated_results(f"/courses/{course_id}/quizzes", {"per_page": 100})
    if not isinstance(listed, list):
        return None
    return any(isinstance(q, dict) and str(q.get("id")) == str(int(quiz_id)) for q in listed)


async def missing_quiz_error(course_id: str, quiz_id: str | int) -> str | None:
    """Refuse a write to a quiz that is deleted or can't be checked."""
    listed = await quiz_is_listed(course_id, quiz_id)
    if listed is None:
        return "❌ Could not check that the quiz still exists in the course. Nothing was written. Retry."
    if not listed:
        return (
            f"❌ Quiz {quiz_id} is not in the course's quiz list, so it has been deleted. Nothing was "
            f"written. It can be restored from /courses/{course_id}/undelete in Canvas."
        )
    return None


def register_educator_quiz_tools(mcp: FastMCP) -> None:
    """Register Classic Quizzes authoring tools (educator)."""

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    @validate_params
    async def list_quiz_questions(course_identifier: str | int, quiz_id: str | int) -> str:
        """List the questions of a Classic quiz (educator): IDs, types, points and a short preview.

        Classic Quizzes only; the question endpoints need edit rights on the quiz.
        Use get_quiz_question for one question's full text and answers. Reads no
        student submissions.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID (from list_quizzes)
        """
        if id_error := numeric_id_error(quiz_id=quiz_id):
            return id_error
        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return error or "Error: course not found"
        quiz = await fetch_quiz(course_id, quiz_id)
        if isinstance(quiz, str):
            return quiz
        questions = await fetch_all_paginated_results(
            f"/courses/{course_id}/quizzes/{quiz_id}/questions", {"per_page": 100}
        )
        if not isinstance(questions, list):
            detail = questions.get("error") if isinstance(questions, dict) else questions
            return f"Error listing questions: {format_canvas_error(detail)}"

        course_display = await _course_label(course_id, course_identifier)
        lines = [
            f"Quiz {fence_untrusted_inline(quiz.get('title', ''), 'quiz title')} in {course_display}",
            *_quiz_summary(quiz),
            f"  settings_sha256: {_settings_sha256(quiz)}",
            *(["  ⚠️  This quiz has been deleted: the course no longer lists it."]
              if await quiz_is_listed(course_id, quiz_id) is False else []),
            *([f"  Note: {SNAPSHOT_RULE}"] if quiz.get("published") else []),
            "",
            f"{len(questions)} question(s):",
        ]
        # Canvas lists questions in quiz order and usually leaves position null.
        for number, question in enumerate(questions, start=1):
            stem = " ".join(strip_html_tags(question.get("question_text") or "").split())
            if len(stem) > STEM_PREVIEW_CHARS:
                stem = stem[:STEM_PREVIEW_CHARS] + "…"
            group = question.get("quiz_group_id")
            lines.append(
                f"- {number}. Question {question.get('id')} ("
                f"{question.get('question_type')}, {question.get('points_possible')} pts"
                f"{f', group {group}' if group else ''})"
            )
            if question.get("question_name"):
                lines.append(f"    Name: {fence_untrusted_inline(question['question_name'], 'question name')}")
            if stem:
                lines.append(f"    Text: {fence_untrusted_inline(stem, 'question text')}")
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    @validate_params
    async def get_quiz_question(course_identifier: str | int, quiz_id: str | int, question_id: str | int) -> str:
        """Get one Classic quiz question in full: text, answers, which are correct, and feedback.

        Prints question_sha256, a hash of the question as Canvas returned it,
        so an edit can be refused if the question changed in the meantime.
        Reads no student submissions.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID
            question_id: Question ID (from list_quiz_questions)
        """
        if id_error := numeric_id_error(quiz_id=quiz_id, question_id=question_id):
            return id_error
        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return error or "Error: course not found"
        question = await make_canvas_request(
            "get", f"/courses/{course_id}/quizzes/{quiz_id}/questions/{question_id}"
        )
        if not isinstance(question, dict):
            return "Error fetching question: unexpected response from Canvas"
        if "error" in question:
            return f"Error fetching question {question_id}: {format_canvas_error(question['error'])}"

        lines = [
            f"Question {question.get('id')} in quiz {quiz_id}",
            f"  Type: {question.get('question_type')}",
            f"  Points: {question.get('points_possible')}",
        ]
        if question.get("quiz_group_id"):
            lines.append(f"  Group: {question['quiz_group_id']}")
        if question.get("question_name"):
            lines.append(f"  Name: {fence_untrusted_inline(question['question_name'], 'question name')}")
        lines.append("  Question text (HTML):")
        lines.append(fence_untrusted(question.get("question_text") or "", "quiz question text"))
        for key, label in (
            ("correct_comments", "Feedback when correct"),
            ("correct_comments_html", "Feedback when correct (HTML)"),
            ("incorrect_comments", "Feedback when incorrect"),
            ("incorrect_comments_html", "Feedback when incorrect (HTML)"),
            ("neutral_comments", "General feedback"),
            ("neutral_comments_html", "General feedback (HTML)"),
        ):
            if question.get(key):
                lines.append(f"  {label}: {fence_untrusted_inline(question[key], 'question feedback')}")
        if question.get("matching_answer_incorrect_matches"):
            lines.append(
                "  Extra (distractor) matches: "
                + fence_untrusted_inline(question["matching_answer_incorrect_matches"], "quiz distractors")
            )
        answers = question.get("answers") or []
        lines.append(f"  Answers ({len(answers)}):")
        for answer in answers:
            if isinstance(answer, dict):
                lines.extend(_answer_lines(answer))
        lines.append(f"  question_sha256: {_question_sha256(question)}")
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=False))
    @validate_params
    async def create_quiz(
        course_identifier: str | int,
        title: str,
        description: str | None = None,
        quiz_type: QuizType = "assignment",
        assignment_group_id: str | int | None = None,
        time_limit: int | None = None,
        shuffle_answers: bool | None = None,
        hide_results: HideResults | None = None,
        show_correct_answers: bool | None = None,
        allowed_attempts: int | None = None,
        scoring_policy: ScoringPolicy | None = None,
        one_question_at_a_time: bool | None = None,
        cant_go_back: bool | None = None,
        due_at: str | None = None,
        unlock_at: str | None = None,
        lock_at: str | None = None,
        access_code: str | None = None,
        allow_duplicate_title: bool = False,
    ) -> str:
        """Create a Classic quiz. It is always created unpublished; publish it later with update_quiz.

        Not idempotent: a repeat makes a second quiz, so by default this refuses
        a title the course already uses. Add questions with the question tools.
        The access code is never shown back; results only say whether one is set.
        A date without a time zone is in the course's local time, and a date
        alone means 11:59 PM (12 AM for unlock_at).

        Args:
            course_identifier: Course code or Canvas ID
            title: Quiz title (1-255 characters)
            description: Instructions shown to students (HTML)
            quiz_type: assignment (graded, default), practice_quiz, graded_survey or survey
            assignment_group_id: Assignment group for a graded quiz
            time_limit: Minutes, 1-1440; leave out for no limit
            shuffle_answers: Shuffle answer order for each student
            hide_results: never, always, or until_after_last_attempt
            show_correct_answers: Let students see correct answers after submitting
            allowed_attempts: -1 for unlimited, or 1-100 (Canvas default 1)
            scoring_policy: keep_highest or keep_latest, when more than one attempt
            one_question_at_a_time: Show one question per page
            cant_go_back: Lock questions after answering (needs one_question_at_a_time)
            due_at: Due date, ISO 8601
            unlock_at: Available-from date, ISO 8601
            lock_at: Available-until date, ISO 8601
            access_code: Code students must type to start the quiz
            allow_duplicate_title: Create even if a quiz with this title exists
        """
        fields, error = _quiz_settings(
            title=title, description=description, quiz_type=quiz_type,
            assignment_group_id=assignment_group_id, time_limit=time_limit,
            shuffle_answers=shuffle_answers, hide_results=hide_results,
            show_correct_answers=show_correct_answers, allowed_attempts=allowed_attempts,
            scoring_policy=scoring_policy, one_question_at_a_time=one_question_at_a_time,
            cant_go_back=cant_go_back, due_at=due_at, unlock_at=unlock_at, lock_at=lock_at,
            access_code=access_code, creating=True,
        )
        if error:
            return error
        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return error or "Error: course not found"

        if not allow_duplicate_title:
            existing = await fetch_all_paginated_results(
                f"/courses/{course_id}/quizzes", {"search_term": title.strip(), "per_page": 100}
            )
            if not isinstance(existing, list):
                return (
                    "❌ Could not check the course for a quiz with this title, so nothing was created. "
                    "Retry, or pass allow_duplicate_title=True to skip the check."
                )
            wanted = title.strip().casefold()
            for quiz in existing:
                if isinstance(quiz, dict) and str(quiz.get("title", "")).strip().casefold() == wanted:
                    return (
                        f"❌ This course already has a quiz titled "
                        f"{fence_untrusted_inline(quiz.get('title'), 'quiz title')} "
                        f"(quiz ID {quiz.get('id')}). Nothing was created. Edit that quiz, choose "
                        "another title, or pass allow_duplicate_title=True."
                    )

        fields["published"] = False
        response = await make_canvas_request("post", f"/courses/{course_id}/quizzes", data={"quiz": fields})
        if not isinstance(response, dict) or "error" in response:
            return write_failure(
                "creating quiz", "the new quiz", response, {"Course": course_id}, secrets=(access_code,)
            )
        quiz_id = response.get("id")
        if not quiz_id:
            return unconfirmed_write_warning(
                "the new quiz", {"Course": course_id},
                "Canvas answered without a quiz ID. Check the course's quizzes in Canvas before retrying.",
            )

        stored = await fetch_quiz(course_id, quiz_id)
        course_display = await _course_label(course_id, course_identifier)
        if isinstance(stored, str):
            return unconfirmed_write_warning(
                "the new quiz", {"Course": course_display, "Quiz ID": quiz_id, "Reason": stored},
                "Canvas created the quiz but it could not be read back. Check it in Canvas.",
            )
        mismatched = _mismatched(fields, stored)
        if mismatched:
            return unconfirmed_write_warning(
                "every setting of the new quiz",
                {"Course": course_display, "Quiz ID": quiz_id,
                 "Settings Canvas stored differently": ", ".join(mismatched)},
                "The quiz exists. Open it in Canvas and check those settings.",
            )
        lines = [
            f"✅ Created quiz {fence_untrusted_inline(stored.get('title'), 'quiz title')} in {course_display} (unpublished).",
            *_quiz_summary(stored),
        ]
        if stored.get("html_url"):
            lines.append(f"  URL: {stored['html_url']}")
        lines.append("  Verified by reading the quiz back from Canvas. Students can't see it until it is published.")
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    @validate_params
    async def update_quiz(
        course_identifier: str | int,
        quiz_id: str | int,
        title: str | None = None,
        description: str | None = None,
        quiz_type: QuizType | None = None,
        assignment_group_id: str | int | None = None,
        time_limit: int | None = None,
        shuffle_answers: bool | None = None,
        hide_results: HideResults | None = None,
        show_correct_answers: bool | None = None,
        allowed_attempts: int | None = None,
        scoring_policy: ScoringPolicy | None = None,
        one_question_at_a_time: bool | None = None,
        cant_go_back: bool | None = None,
        due_at: str | None = None,
        unlock_at: str | None = None,
        lock_at: str | None = None,
        access_code: str | None = None,
        published: bool | None = None,
        expect_settings_sha256: str | None = None,
        confirmation_token: str | None = None,
    ) -> str:
        """Change a Classic quiz's settings, or publish or unpublish it.

        Only the arguments you pass change. Publishing makes the quiz visible to
        students and is when Canvas rebuilds the copy they take; unpublishing is
        refused once students have submitted. Two cases need two calls (preview,
        then confirm with the token): changing a graded quiz to practice_quiz or
        survey (Canvas deletes its gradebook column and submissions), and
        changing hide_results or show_correct_answers after students have
        submitted. Publishing a graded quiz can notify students. The access code
        is never shown back. A date without a time zone is in the course's local
        time, and a date alone means 11:59 PM (12 AM for unlock_at).

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID
            title: New title
            description: New instructions (HTML); replaces the whole description
            quiz_type: assignment, practice_quiz, graded_survey or survey
            assignment_group_id: Assignment group (graded quizzes)
            time_limit: Minutes, 1-1440; 0 removes the limit
            shuffle_answers: Shuffle answer order
            hide_results: never, always, or until_after_last_attempt
            show_correct_answers: Let students see correct answers after submitting
            allowed_attempts: -1 for unlimited, or 1-100
            scoring_policy: keep_highest or keep_latest
            one_question_at_a_time: Show one question per page
            cant_go_back: Lock questions after answering
            due_at: Due date, ISO 8601; empty string clears it
            unlock_at: Available-from date, ISO 8601; empty string clears it
            lock_at: Available-until date, ISO 8601; empty string clears it
            access_code: New access code; empty string removes it
            published: True to publish, False to unpublish
            expect_settings_sha256: settings_sha256 when you read the quiz (list_quiz_questions prints it); refuse if it changed
            confirmation_token: Token from the preview, when one was required
        """
        if id_error := numeric_id_error(quiz_id=quiz_id):
            return id_error
        fields, error = _quiz_settings(
            title=title, description=description, quiz_type=quiz_type,
            assignment_group_id=assignment_group_id, time_limit=time_limit,
            shuffle_answers=shuffle_answers, hide_results=hide_results,
            show_correct_answers=show_correct_answers, allowed_attempts=allowed_attempts,
            scoring_policy=scoring_policy, one_question_at_a_time=one_question_at_a_time,
            cant_go_back=cant_go_back, due_at=due_at, unlock_at=unlock_at, lock_at=lock_at,
            access_code=access_code, creating=False,
        )
        if error:
            return error
        if published is not None:
            fields["published"] = published
        if not fields:
            return "❌ No settings to change: pass at least one field. Nothing was written."

        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return error or "Error: course not found"
        current = await fetch_quiz(course_id, quiz_id)
        if isinstance(current, str):
            return current
        if missing := await missing_quiz_error(course_id, quiz_id):
            return missing
        settings_hash = _settings_sha256(current)
        if expect_settings_sha256 is not None and expect_settings_sha256.strip().lower() != settings_hash:
            return (
                "❌ The quiz's settings changed since they were read. Nothing was written.\n"
                f"  Current settings_sha256: {settings_hash}\n"
                "Read the quiz again (list_quiz_questions), then retry."
            )

        submissions = _has_submissions(current)
        if published is False and current.get("published") and submissions is True:
            return (
                "❌ Canvas does not allow unpublishing a quiz that students have already submitted. "
                "Nothing was written. To stop new attempts, set lock_at instead."
            )

        old_type = current.get("quiz_type")
        risks = []
        if quiz_type in UNGRADED_QUIZ_TYPES and old_type in GRADED_QUIZ_TYPES:
            risks.append(
                f"⚠️  Changing from {old_type} to {quiz_type} makes the quiz ungraded: Canvas deletes "
                "its assignment (gradebook column) and every submission and grade in it."
            )
        changed_visibility = [f for f in RESULT_VISIBILITY_FIELDS if f in fields]
        if changed_visibility and submissions is not False:
            risks.append(
                f"⚠️  Students have {'' if submissions else 'possibly '}already submitted; changing "
                f"{', '.join(changed_visibility)} changes what they can see about their results."
            )

        course_display = await _course_label(course_id, course_identifier)
        shown_title = fence_untrusted_inline(current.get("title", ""), "quiz title")
        if risks:
            fingerprint = _UPDATE_QUIZ_GUARD.fingerprint(
                "update_quiz", str(course_id), str(quiz_id), settings_hash, str(submissions),
                *(f"{k}={_fingerprint_value(k, v)}" for k, v in sorted(fields.items())),
            )
            if not confirmation_token:
                preview = "\n".join([
                    f"Would update quiz {shown_title} in {course_display}",
                    *_quiz_summary(current),
                    f"  Submissions: {_submissions_label(current)}",
                    "  Changes: " + ", ".join(
                        f"{k} → {_secret_free_value(k, v)}" for k, v in sorted(fields.items())
                    ),
                    *risks,
                ])
                return preview_with_token(
                    _UPDATE_QUIZ_GUARD, fingerprint, "update_quiz", preview, action="update"
                )
            error = redeem_confirmation(_UPDATE_QUIZ_GUARD, confirmation_token, fingerprint)
            if error:
                return error

        response = await make_canvas_request(
            "put", f"/courses/{course_id}/quizzes/{quiz_id}",
            data={"quiz": fields},
        )
        if not isinstance(response, dict) or "error" in response:
            return write_failure(
                "updating quiz", "the quiz update", response, {"Course": course_display, "Quiz ID": quiz_id},
                secrets=(access_code, current.get("access_code")),
            )

        stored = await fetch_quiz(course_id, quiz_id)
        if isinstance(stored, str):
            return unconfirmed_write_warning(
                "the quiz update", {"Course": course_display, "Quiz ID": quiz_id, "Reason": stored},
                "Canvas accepted the change but the quiz could not be read back. Check it in Canvas.",
            )
        mismatched = _mismatched(fields, stored)
        if mismatched:
            return unconfirmed_write_warning(
                "the quiz update",
                {"Course": course_display, "Quiz ID": quiz_id,
                 "Settings Canvas did not store as sent": ", ".join(mismatched)},
                "Canvas accepted the request but stored something else. Open the quiz in Canvas "
                "and check those settings before retrying.",
            )

        lines = [
            f"✅ Updated quiz {fence_untrusted_inline(stored.get('title'), 'quiz title')} in {course_display}.",
            *_quiz_summary(stored),
            "  Changed: " + ", ".join(
                f"{k} → {_secret_free_value(k, v)}" if k in ("access_code", "published") else k
                for k, v in sorted(fields.items())
            ),
        ]
        if published is True and not current.get("published"):
            lines.append("  Students can now see the quiz (subject to its availability dates).")
            if stored.get("quiz_type") in GRADED_QUIZ_TYPES:
                lines.append("  Canvas may also send them its 'Assignment Created' notification.")
        lines.append(f"  settings_sha256: {_settings_sha256(stored)}")
        if stored.get("html_url"):
            lines.append(f"  URL: {stored['html_url']}")
        lines.append("  Verified by reading the quiz back from Canvas.")
        return "\n".join(lines)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True))
    @validate_params
    async def delete_quiz_with_confirmation(
        course_identifier: str | int,
        quiz_id: str | int,
        require_title_match: str | None = None,
        confirmation_token: str | None = None,
    ) -> str:
        """Delete a Classic quiz. Two-step: preview first, then confirm with the token.

        Canvas soft-deletes the quiz and its linked assignment (gradebook
        column); it can be restored from the course's "undelete" page in Canvas
        (/courses/<id>/undelete), not through this server.

        Args:
            course_identifier: Course code or Canvas ID
            quiz_id: Classic quiz ID
            require_title_match: Only delete if the quiz title is exactly this
            confirmation_token: Token from the preview call; omit to preview
        """
        if id_error := numeric_id_error(quiz_id=quiz_id):
            return id_error
        course_id, error = await _resolve(course_identifier)
        if course_id is None:
            return error or "Error: course not found"
        quiz = await fetch_quiz(course_id, quiz_id)
        if isinstance(quiz, str):
            return quiz

        if missing := await missing_quiz_error(course_id, quiz_id):
            return missing

        title = quiz.get("title", "")
        shown_title = fence_untrusted_inline(title, "quiz title")
        if require_title_match is not None and title != require_title_match:
            return (
                "❌ Title mismatch — deletion aborted.\n\n"
                f"  Expected: {require_title_match}\n"
                f"  Actual:   {shown_title}"
            )

        course_display = await _course_label(course_id, course_identifier)
        fingerprint = _DELETE_QUIZ_GUARD.fingerprint(
            "delete_quiz_with_confirmation", str(course_id), str(quiz_id), title,
            _settings_sha256(quiz), str(_has_submissions(quiz)),
        )
        if not confirmation_token:
            lines = [
                f"Would delete quiz {shown_title} from course {course_display}",
                *_quiz_summary(quiz),
                f"  Submissions: {_submissions_label(quiz)}",
            ]
            if quiz.get("assignment_id"):
                lines.append(
                    f"  Linked assignment {quiz['assignment_id']} (gradebook column) is deleted with it."
                )
            lines.append(
                f"  Canvas soft-deletes it: restorable from /courses/{course_id}/undelete in Canvas."
            )
            return preview_with_token(
                _DELETE_QUIZ_GUARD, fingerprint, "delete_quiz_with_confirmation", "\n".join(lines)
            )
        error = redeem_confirmation(_DELETE_QUIZ_GUARD, confirmation_token, fingerprint)
        if error:
            return error

        response = await make_canvas_request("delete", f"/courses/{course_id}/quizzes/{quiz_id}")
        if isinstance(response, dict) and "error" in response:
            return f"Error deleting quiz {shown_title}: {format_canvas_error(response['error'])}"

        listed = await quiz_is_listed(course_id, quiz_id)
        if listed is not False:
            return unconfirmed_write_warning(
                "the quiz deletion", {"Course": course_display, "Quiz ID": quiz_id},
                "Canvas accepted the request but the quiz list "
                f"{'still shows the quiz' if listed else 'could not be read'}. Check the course in Canvas.",
            )
        return "\n".join([
            f"✅ Deleted quiz {shown_title} from {course_display}.",
            f"  Quiz ID: {quiz_id}",
            f"  Restorable from /courses/{course_id}/undelete in Canvas.",
            "  Verified: the course no longer lists the quiz.",
        ])
