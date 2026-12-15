"""New Quizzes settings: what callers pass, what Canvas stores, and how they compare.

Everything goes through one comparable form, ``settings_view``. The tools check
a write by comparing every setting before and after it, because the API drops
fields it doesn't know without an error and replaces ``multiple_attempts`` and
``result_view_settings`` whole.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC
from typing import Any, Literal

from pydantic import Field

from ..core.dates import format_date, parse_date, typed_date
from ..core.new_quiz_base import _dict
from ..core.new_quiz_schema import clean_html, link_problem
from ..core.quiz_question_schema import _Strict, html_problem, visible
from ..core.validation import numeric_id_error
from .quizzes import (
    DATE_FIELDS,
    MAX_ALLOWED_ATTEMPTS,
    MAX_HTML_CHARS,
    MAX_TIME_LIMIT_MINUTES,
    MAX_TITLE_CHARS,
    _validate_access_code,
    _validate_text,
)

NewScoringPolicy = Literal["keep_highest", "keep_latest", "keep_average", "keep_first"]
NewCalculator = Literal["none", "basic", "scientific"]


class StudentResults(_Strict):
    """What students see after they submit. Parts left out stay as they are; on a
    new quiz they are shown. Hiding a part hides the parts that need it."""

    points_awarded: bool | None = None
    points_possible: bool | None = None
    questions: bool | None = None
    question_feedback: bool | None = Field(default=None, description="Needs questions")
    responses: Literal["never", "always", "once_per_attempt", "after_last_attempt", "once_after_last_attempt"] | None = (
        Field(default=None, description="Their own answers. Needs questions"))
    correctness: Literal["never", "always", "after_last_attempt"] | None = Field(
        default=None, description="Which answers were right or wrong. Needs responses")
    correct_answers: bool | None = Field(default=None, description="Needs correctness")


_ALL_SHOWN: dict[str, Any] = {
    "points_awarded": True, "points_possible": True, "questions": True, "question_feedback": True,
    "responses": "always", "correctness": "always", "correct_answers": True,
}
_HIDDEN = (False, "never")
_NEEDS = (
    ("question_feedback", "questions"), ("responses", "questions"), ("correctness", "responses"),
    ("correct_answers", "correctness"),
)
_RESULT_LABELS = {
    "points_awarded": "points earned", "points_possible": "points possible", "questions": "the questions",
    "question_feedback": "feedback", "responses": "their own answers", "correctness": "which were right",
    "correct_answers": "the correct answers",
}
_RESULT_DATES = {
    "responses": ("show_item_responses_at", "hide_item_responses_at"),
    "correctness": ("show_item_response_correctness_at", "hide_item_response_correctness_at"),
}
# Canvas's switches for the two parts that also say when they are shown.
_RESPONSE, _CORRECTNESS = "display_item_response", "display_item_response_correctness"


def _utc(value: Any) -> str | None:
    """A date in one form, so the same moment compares equal however it is written."""
    parsed = parse_date(str(value)) if value else None
    return parsed.astimezone(UTC).isoformat() if parsed else None


def results_view(raw: dict[str, Any]) -> dict[str, Any] | None:
    """What students effectively see, or None when Canvas has nothing stored."""
    if not raw:
        return None
    if not raw.get("result_view_restricted"):
        return dict(_ALL_SHOWN)
    questions = bool(raw.get("display_items"))
    responses = questions and bool(raw.get(_RESPONSE))
    correctness = responses and bool(raw.get(_CORRECTNESS))
    view: dict[str, Any] = {
        "points_awarded": bool(raw.get("display_points_awarded")),
        "points_possible": bool(raw.get("display_points_possible")),
        "questions": questions,
        "question_feedback": questions and bool(raw.get("display_item_feedback")),
        "responses": (raw.get(f"{_RESPONSE}_qualifier") or "always") if responses else "never",
        "correctness": (raw.get(f"{_CORRECTNESS}_qualifier") or "always") if correctness else "never",
        "correct_answers": correctness and bool(raw.get("display_item_correct_answer")),
    }
    for part, names in _RESULT_DATES.items():
        for name in names:
            if view[part] != "never" and raw.get(name):
                view[name] = _utc(raw[name])
    return view


def _results_payload(view: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """The complete ``result_view_settings``: Canvas drops whatever is left out."""
    payload = {
        "result_view_restricted": view != _ALL_SHOWN,
        "display_points_awarded": view["points_awarded"],
        "display_points_possible": view["points_possible"],
        "display_items": view["questions"],
        "display_item_feedback": view["question_feedback"],
        _RESPONSE: view["responses"] != "never",
        f"{_RESPONSE}_qualifier": "always" if view["responses"] == "never" else view["responses"],
        _CORRECTNESS: view["correctness"] != "never",
        f"{_CORRECTNESS}_qualifier": "always" if view["correctness"] == "never" else view["correctness"],
        "display_item_correct_answer": view["correct_answers"],
    }
    return payload | {name: raw[name] for names in _RESULT_DATES.values() for name in names if name in view}


def _merge_results(
    given: "StudentResults | Literal['all']", current: dict[str, Any] | None
) -> tuple[dict[str, Any], str | None]:
    if given == "all":
        return dict(_ALL_SHOWN), None
    assert isinstance(given, StudentResults)
    asked = given.model_dump(exclude_none=True)
    merged = {**(current or _ALL_SHOWN), **asked}
    if "after_last" in str(asked.get("responses")) and "correctness" not in asked and merged["correctness"] == "always":
        # Canvas has a separate setting for this one. Left at "always" it could
        # show the right answers while a student still has attempts left.
        merged["correctness"] = "after_last_attempt"
    for part, needed in _NEEDS:
        if merged[needed] in _HIDDEN and merged[part] not in _HIDDEN:
            if part in asked:
                return {}, (
                    f"❌ student_results: {part} needs {needed} to be shown too (Canvas ignores it otherwise). "
                    "Nothing was written."
                )
            merged[part] = "never" if part in _RESULT_DATES else False
    for part, names in _RESULT_DATES.items():
        if merged[part] == "never":
            for name in names:
                merged.pop(name, None)
    return merged, None


def results_text(view: dict[str, Any] | None) -> str:
    if view is None:
        return "no setting stored; open the quiz's settings in Canvas to check"
    if view == _ALL_SHOWN:
        return "everything, including the correct answers"
    shown = [
        label + (f" ({str(view[part]).replace('_', ' ')})" if view[part] not in (True, "always") else "")
        for part, label in _RESULT_LABELS.items() if view[part] not in _HIDDEN
    ]
    if view["correct_answers"] and (view["correctness"] != "always" or any(d in view for d in _RESULT_DATES["correctness"])):
        shown[-1] += " (Canvas has no separate timing for these)"  # whether they wait too isn't documented
    hidden = [label for part, label in _RESULT_LABELS.items() if view[part] in _HIDDEN]
    dates = [f"{name} {format_date(view[name])}" for names in _RESULT_DATES.values() for name in names if name in view]
    return (", ".join(shown) or "nothing") + (f"; hidden: {', '.join(hidden)}" if hidden else "") + "".join(
        f"; {d}" for d in dates)


def settings_view(quiz: dict[str, Any]) -> dict[str, Any]:
    """Every setting these tools can change or must not disturb, in comparable form."""
    raw = _dict(quiz.get("quiz_settings"))
    attempts, points = _dict(raw.get("multiple_attempts")), quiz.get("points_possible")
    several = bool(attempts.get("multiple_attempts_enabled"))
    limited = several and bool(attempts.get("attempt_limit")) and bool(attempts.get("max_attempts"))
    one_at_a_time = raw.get("one_at_a_time_type") == "question"
    has_filter = bool(raw.get("filter_ip_address"))
    return {
        "title": (quiz.get("title") or "").strip(),
        "instructions": visible(quiz.get("instructions")),
        "points_possible": float(points) if points is not None else None,
        "assignment_group_id": str(quiz["assignment_group_id"]) if quiz.get("assignment_group_id") else None,
        **{field: _utc(quiz.get(field)) for field in DATE_FIELDS},
        "time_limit": int(raw.get("session_time_limit_in_seconds") or 0) if raw.get("has_time_limit") else 0,
        "allowed_attempts": int(attempts["max_attempts"]) if limited else -1 if several else 1,
        "scoring_policy": f"keep_{attempts.get('score_to_keep') or 'highest'}" if several else None,
        "shuffle_answers": bool(raw.get("shuffle_answers")),
        "shuffle_questions": bool(raw.get("shuffle_questions")),
        "one_question_at_a_time": one_at_a_time,
        "cant_go_back": one_at_a_time and raw.get("allow_backtracking") is False,
        "calculator": raw.get("calculator_type") or "none",
        "access_code": access_code_label(quiz),
        "settings returned by Canvas": bool(raw),
        "student_results": results_view(_dict(raw.get("result_view_settings"))),
        # Set only in Canvas. Compared so an update can't change them unnoticed.
        "waiting time between attempts":
            attempts.get("cooling_period_seconds") if several and attempts.get("cooling_period") else None,
        "IP filter": json.dumps(_dict(raw.get("filters")).get("ips") or [], default=str) if has_filter else None,
    }


def access_code_label(quiz: dict[str, Any]) -> str:
    return "set" if _dict(quiz.get("quiz_settings")).get("require_student_access_code") else "not set"


def settings_sha256(quiz: dict[str, Any]) -> str:
    """Hash of the quiz's settings, so an edit can be refused if they changed.

    The access code goes in only as set or not set: a plain hash of a short
    code could be guessed back.
    """
    view = {**settings_view(quiz), "instructions": clean_html(quiz.get("instructions"))}
    return hashlib.sha256(json.dumps(view, sort_keys=True, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class Settings:
    """The caller's settings, as passed."""

    title: str | None = None
    instructions: str | None = None
    points_possible: float | None = None
    assignment_group_id: str | int | None = None
    due_at: str | None = None
    unlock_at: str | None = None
    lock_at: str | None = None
    time_limit: int | None = None
    allowed_attempts: int | None = None
    scoring_policy: str | None = None
    shuffle_answers: bool | None = None
    shuffle_questions: bool | None = None
    one_question_at_a_time: bool | None = None
    cant_go_back: bool | None = None
    calculator: str | None = None
    access_code: str | None = None
    student_results: "StudentResults | Literal['all'] | None" = None

    def given(self) -> list[str]:
        return [name for name in self.__dataclass_fields__ if getattr(self, name) is not None]


def input_error(given: Settings, *, creating: bool) -> str | None:
    """Problems that need no look at Canvas."""
    for error in (
        _validate_text(given.title, "title", MAX_TITLE_CHARS),
        _validate_text(given.instructions, "instructions", MAX_HTML_CHARS, allow_empty=True),
        _validate_access_code(given.access_code, allow_remove=not creating),
        numeric_id_error(assignment_group_id=given.assignment_group_id),
    ):
        if error:
            return error
    if given.instructions and (problem := html_problem(given.instructions) or link_problem(given.instructions)):
        return f"❌ instructions {problem} Nothing was written."
    if isinstance(given.student_results, StudentResults) and not given.student_results.model_dump(exclude_none=True):
        return "❌ student_results is empty: pass the parts to change, or \"all\". Nothing was written."
    if given.points_possible is not None and not 0 < given.points_possible <= 100_000:
        return "❌ points_possible must be greater than 0: Canvas gives everyone 0 otherwise. Nothing was written."
    if given.time_limit is not None and not 0 <= given.time_limit <= MAX_TIME_LIMIT_MINUTES:
        return f"❌ time_limit must be 1 to {MAX_TIME_LIMIT_MINUTES} minutes, or 0 for no limit. Nothing was written."
    attempts = given.allowed_attempts
    if attempts is not None and attempts != -1 and not 1 <= attempts <= MAX_ALLOWED_ATTEMPTS:
        return f"❌ allowed_attempts must be -1 (unlimited) or 1 to {MAX_ALLOWED_ATTEMPTS}. Nothing was written."
    return None


def plan_settings(given: Settings, quiz: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """(``quiz`` payload, the settings_view values it should lead to, error).

    ``quiz`` is the stored quiz on update. Values that only work as a pair in
    Canvas (a limit and its switch) are always sent together.
    """
    creating = quiz is None
    now = settings_view(quiz or {})
    raw = _dict((quiz or {}).get("quiz_settings"))
    payload: dict[str, Any] = {}
    sent: dict[str, Any] = {}
    expected: dict[str, Any] = {}

    if given.title is not None:
        payload["title"], expected["title"] = given.title, given.title.strip()
    if given.instructions is not None:
        payload["instructions"], expected["instructions"] = given.instructions, visible(given.instructions)
    if given.points_possible is not None:
        payload["points_possible"] = expected["points_possible"] = float(given.points_possible)
    if given.assignment_group_id is not None:
        payload["assignment_group_id"] = int(str(given.assignment_group_id))
        expected["assignment_group_id"] = str(payload["assignment_group_id"])
    for field in DATE_FIELDS:
        value = getattr(given, field)
        if value == "" and not creating:
            payload[field], expected[field] = "", None  # an empty string is what clears a date
        elif value is not None:
            parsed, error = typed_date(field, value)
            if parsed is None:
                return {}, {}, f"❌ {error}"
            payload[field], expected[field] = parsed.isoformat(), _utc(parsed.isoformat())
    dates = {field: parse_date(expected.get(field, now[field])) for field in DATE_FIELDS}
    for first, last in (("unlock_at", "due_at"), ("due_at", "lock_at"), ("unlock_at", "lock_at")):
        start, end = dates[first], dates[last]
        if (first in expected or last in expected) and start and end and start > end:
            return {}, {}, (
                f"❌ {first} ({format_date(start.isoformat())}) is after {last} ({format_date(end.isoformat())}). "
                "Nothing was written."
            )

    if given.time_limit is not None:
        seconds = given.time_limit * 60
        sent |= {"has_time_limit": bool(seconds), "session_time_limit_in_seconds": seconds or None}
        expected["time_limit"] = seconds
    if given.allowed_attempts is not None or given.scoring_policy is not None:
        attempts = given.allowed_attempts if given.allowed_attempts is not None else now["allowed_attempts"]
        policy = given.scoring_policy or now["scoring_policy"] or "keep_highest"
        if attempts == 1:
            if given.scoring_policy:
                return {}, {}, "❌ scoring_policy needs allowed_attempts above 1, or -1. Nothing was written."
            sent["multiple_attempts"] = {"multiple_attempts_enabled": False}
            expected |= {"allowed_attempts": 1, "scoring_policy": None, "waiting time between attempts": None}
        else:
            old = _dict(raw.get("multiple_attempts"))
            # A waiting time from before attempts were turned off must not come back.
            stale = old.get("cooling_period") and not old.get("multiple_attempts_enabled")
            leftover = {"cooling_period": False, "cooling_period_seconds": None} if stale else {}
            sent["multiple_attempts"] = {
                "cooling_period": False, **old, **leftover, "multiple_attempts_enabled": True, "attempt_limit": attempts != -1,
                "max_attempts": attempts if attempts != -1 else None, "score_to_keep": policy.removeprefix("keep_"),
            }
            expected |= {"allowed_attempts": attempts, "scoring_policy": policy}
    for name in ("shuffle_answers", "shuffle_questions"):
        if (value := getattr(given, name)) is not None:
            sent[name] = expected[name] = value
    if given.one_question_at_a_time is not None or given.cant_go_back is not None:
        single = given.one_question_at_a_time if given.one_question_at_a_time is not None else now["one_question_at_a_time"]
        locked = given.cant_go_back if given.cant_go_back is not None else now["cant_go_back"] and single
        if locked and not single:
            return {}, {}, "❌ cant_go_back needs one_question_at_a_time=True. Nothing was written."
        sent |= {"one_at_a_time_type": "question" if single else "none", "allow_backtracking": not locked}
        expected |= {"one_question_at_a_time": single, "cant_go_back": bool(locked)}
    if given.calculator is not None:
        sent["calculator_type"] = expected["calculator"] = given.calculator
    if given.access_code is not None:
        sent |= {"require_student_access_code": bool(given.access_code), "student_access_code": given.access_code or None}
        expected["access_code"] = "set" if given.access_code else "not set"
    if given.student_results is not None or creating:
        # Always sent on create: Canvas doesn't say what an absent value means.
        view, error = _merge_results(given.student_results or "all", now["student_results"])
        if error:
            return {}, {}, error
        sent["result_view_settings"] = _results_payload(view, _dict(raw.get("result_view_settings")))
        expected["student_results"] = view

    if sent:
        if quiz is not None and not raw:
            return {}, {}, (
                "❌ Canvas doesn't return this quiz's settings, which happens with quizzes migrated from Classic. "
                "Change them in Canvas. Nothing was written."
            )
        payload["quiz_settings"] = sent
    return payload, expected, None


def code_in_force(quiz: dict[str, Any]) -> Any:
    """The code students must type now, or None. Only for comparing: never print or hash it."""
    raw = _dict(quiz.get("quiz_settings"))
    return raw.get("student_access_code") if raw.get("require_student_access_code") else None


def code_problem(given: Settings, quiz: dict[str, Any]) -> list[str]:
    """Names the access code when it can't be confirmed that Canvas stored the one sent."""
    if not given.access_code:
        return []
    stored = _dict(quiz.get("quiz_settings")).get("student_access_code")
    if not isinstance(stored, str) or not stored.strip("*•"):
        return ["access_code (Canvas didn't return it; check it in Canvas)"]
    return [] if stored == given.access_code else ["access_code"]


def lost_dates(before: dict[str, Any] | None, after: dict[str, Any] | None) -> list[str]:
    """Release dates that went away with a hidden part; these tools can't set them again."""
    return [
        f"  ⚠️  Removed with {part}: {name} {format_date(before[name])}. These tools can't set it again, so set it in "
        "Canvas before you show this part."
        for part, names in _RESULT_DATES.items() for name in names if before and name in before and name not in (after or {})
    ]


def setting_text(name: str, value: Any) -> str:
    if name == "time_limit":
        return f"{value // 60} minutes" if value else "none"
    if name == "allowed_attempts":
        return "unlimited" if value == -1 else str(value)
    if name == "student_results":
        return results_text(value)
    if name in DATE_FIELDS:
        return format_date(value) if value else "none"
    if name == "points_possible":
        return f"{value:g}" if value is not None else "none"
    return str(value)
