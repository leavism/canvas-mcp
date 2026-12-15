"""Typed Classic quiz questions and their mapping to Canvas's parser fields.

Canvas stores almost anything it is sent, so the checks live here: one strict
model per question type, joined as a discriminated union on ``question_type``.
Callers never supply raw Canvas keys.

Facts from the canvas-lms source (read 2026-12-14) that shape the mapping:

- The answer parsers read ``answer_weight``, ``answer_exact``,
  ``answer_match_left`` and so on, but store ``weight``, ``exact`` and
  ``left``. An update without ``answers`` re-parses the STORED answers, which
  zeroes numerical answers, blanks matching pairs and resets dropdown weights.
  So an update must always send the complete question.
- Regrades match earlier student responses by answer ID (match ID for
  matching), so an update has to send the IDs of the answers it keeps.
- With no correct choice Canvas silently marks the first one correct.
- A field over its length limit raises a server error: 16 KB for question and
  answer text, 5 KB for question-level feedback.
- ``blank_id`` is interpolated into a regular expression unescaped.
- HTML is sanitized: unknown tags such as ``<String>`` disappear.
"""

import re
from collections import Counter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .html import iter_html_tags, strip_html_tags

MAX_TEXT_CHARS = 16_384
MAX_FEEDBACK_CHARS = 5_120
BLANK_RE = re.compile(r"\[([A-Za-z0-9_-]{1,64})\]")

Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]
Feedback = Annotated[str, Field(max_length=MAX_FEEDBACK_CHARS)]
AnswerId = Annotated[int, Field(ge=1)]
BlankId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Number = Annotated[float, Field(allow_inf_nan=False)]

HTML_FIELDS = frozenset({
    "question_text", "html", "feedback", "correct_feedback", "incorrect_feedback",
    "general_feedback", "true_feedback", "false_feedback",
})

# Tags an instructor plausibly means as markup. Anything else in an HTML field
# is most likely unescaped code (List<String>, #include <vector>), which Canvas
# would drop without saying so.
KNOWN_TAGS = frozenset("""
a abbr address article aside audio b bdo big blockquote br caption cite code col colgroup dd del
details dfn div dl dt em figcaption figure font footer h1 h2 h3 h4 h5 h6 header hr i iframe img ins
kbd li mark nav ol p picture pre q rp rt ruby s samp section small source span strike strong sub
summary sup table tbody td tfoot th thead time tr track tt u ul var video wbr
math annotation semantics mi mn mo ms mspace mtext mrow mfrac msqrt mroot mstyle mpadded mphantom
mfenced menclose msub msup msubsup munder mover munderover mtable mtr mtd
""".split())


def _drop_titles(schema: Any) -> None:
    """Remove pydantic's generated titles and defaults of null: they repeat the
    field names, and every client loads this schema (11 types, two tools)."""
    if isinstance(schema, dict):
        if isinstance(schema.get("title"), str):
            del schema["title"]
        if "default" in schema and schema["default"] is None:
            del schema["default"]
        for value in schema.values():
            _drop_titles(value)
    elif isinstance(schema, list):
        for value in schema:
            _drop_titles(value)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_drop_titles)


class _Answer(_Strict):
    feedback: Feedback | None = None
    id: AnswerId | None = None


class Choice(_Answer):
    text: Text | None = None
    html: Text | None = None
    correct: bool

    @model_validator(mode="after")
    def _one_content(self) -> "Choice":
        if bool((self.text or "").strip()) == bool((self.html or "").strip()):
            raise ValueError("each answer needs text or html, and not both")
        return self


class AcceptedAnswer(_Answer):
    text: Text


class BlankAnswer(_Answer):
    blank_id: BlankId = Field(description="Name of the [blank] in question_text, without brackets")
    text: Text


class DropdownChoice(BlankAnswer):
    correct: bool


class MatchPair(_Answer):
    left: Text
    right: Text


class ExactNumber(_Answer):
    kind: Literal["exact"]
    value: Number
    margin: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0


class NumberRange(_Answer):
    kind: Literal["range"]
    start: Number
    end: Number

    @model_validator(mode="after")
    def _ordered(self) -> "NumberRange":
        if self.start > self.end:
            raise ValueError("range start must not be greater than end")
        return self


class PreciseNumber(_Answer):
    kind: Literal["precision"]
    value: Number
    digits: Annotated[int, Field(ge=1, le=16)] = Field(description="Significant digits that must match")


NumericalAnswer = Annotated[ExactNumber | NumberRange | PreciseNumber, Field(discriminator="kind")]


class _Question(_Strict):
    question_text: Text
    name: Annotated[str, Field(max_length=255)] | None = None
    correct_feedback: Feedback | None = None
    incorrect_feedback: Feedback | None = None
    general_feedback: Feedback | None = None


class _Scored(_Question):
    points: Annotated[float, Field(ge=0, le=1000, allow_inf_nan=False)]


def _no_duplicates(values: list[str], what: str) -> None:
    repeated = [v for v, n in Counter(values).items() if n > 1]
    if repeated:
        raise ValueError(f"{what} must be different from each other")


class MultipleChoice(_Scored):
    question_type: Literal["multiple_choice"]
    answers: Annotated[list[Choice], Field(min_length=2, max_length=20)]

    @model_validator(mode="after")
    def _check(self) -> "MultipleChoice":
        if sum(a.correct for a in self.answers) != 1:
            raise ValueError("multiple_choice needs exactly one correct answer")
        _no_duplicates([a.text or a.html or "" for a in self.answers], "answers")
        return self


class MultipleAnswers(_Scored):
    question_type: Literal["multiple_answers"]
    answers: Annotated[list[Choice], Field(min_length=2, max_length=20)]

    @model_validator(mode="after")
    def _check(self) -> "MultipleAnswers":
        if not any(a.correct for a in self.answers):
            raise ValueError("multiple_answers needs at least one correct answer")
        _no_duplicates([a.text or a.html or "" for a in self.answers], "answers")
        return self


class TrueFalse(_Scored):
    question_type: Literal["true_false"]
    correct_answer: bool
    true_feedback: Feedback | None = None
    false_feedback: Feedback | None = None


class ShortAnswer(_Scored):
    question_type: Literal["short_answer"]
    answers: Annotated[list[AcceptedAnswer], Field(min_length=1, max_length=50)] = Field(
        description="Every accepted answer")

    @model_validator(mode="after")
    def _check(self) -> "ShortAnswer":
        _no_duplicates([a.text for a in self.answers], "accepted answers")
        return self


def _check_blanks(question_text: str, answers: list[Any]) -> None:
    in_text = set(BLANK_RE.findall(question_text))
    unknown = sorted({a.blank_id for a in answers} - in_text)
    if unknown:
        raise ValueError(f"question_text has no [{unknown[0]}]; every blank_id must appear in it in square brackets")
    _no_duplicates([f"{a.blank_id}\0{a.text}" for a in answers], "answers for one blank")


class FillInMultipleBlanks(_Scored):
    question_type: Literal["fill_in_multiple_blanks"]
    answers: Annotated[list[BlankAnswer], Field(min_length=1, max_length=50)] = Field(
        description="Every accepted answer for every [blank]")

    @model_validator(mode="after")
    def _check(self) -> "FillInMultipleBlanks":
        _check_blanks(self.question_text, self.answers)
        return self


class MultipleDropdowns(_Scored):
    question_type: Literal["multiple_dropdowns"]
    answers: Annotated[list[DropdownChoice], Field(min_length=2, max_length=50)]

    @model_validator(mode="after")
    def _check(self) -> "MultipleDropdowns":
        _check_blanks(self.question_text, self.answers)
        for blank in {a.blank_id for a in self.answers}:
            if sum(a.correct for a in self.answers if a.blank_id == blank) != 1:
                raise ValueError(f"dropdown [{blank}] needs exactly one correct choice")
        return self


class Matching(_Scored):
    question_type: Literal["matching"]
    pairs: Annotated[list[MatchPair], Field(min_length=1, max_length=30)]
    distractors: Annotated[list[Annotated[str, Field(min_length=1, max_length=255)]], Field(max_length=30)] = Field(
        default_factory=list, description="Extra wrong options for the right side; always send the full list")

    @model_validator(mode="after")
    def _check(self) -> "Matching":
        _no_duplicates([p.left for p in self.pairs], "left sides")
        _no_duplicates(self.distractors, "distractors")
        if any("\n" in d for d in self.distractors):
            raise ValueError("a distractor cannot contain a line break")
        if set(self.distractors) & {p.right for p in self.pairs}:
            raise ValueError("a distractor cannot equal a correct right side")
        return self


class Numerical(_Scored):
    question_type: Literal["numerical"]
    answers: Annotated[list[NumericalAnswer], Field(min_length=1, max_length=20)]


class Essay(_Scored):
    question_type: Literal["essay"]


class FileUpload(_Scored):
    question_type: Literal["file_upload"]


class TextOnly(_Question):
    """Text between questions: no answer and no points."""

    question_type: Literal["text_only"]


QuizQuestionInput = Annotated[
    MultipleChoice | TrueFalse | MultipleAnswers | ShortAnswer | FillInMultipleBlanks
    | MultipleDropdowns | Matching | Numerical | Essay | FileUpload | TextOnly,
    Field(discriminator="question_type"),
]
AnyQuestion = (
    MultipleChoice | TrueFalse | MultipleAnswers | ShortAnswer | FillInMultipleBlanks
    | MultipleDropdowns | Matching | Numerical | Essay | FileUpload | TextOnly
)

# Canvas offers regrading for these types only.
REGRADABLE_TYPES = frozenset({"multiple_choice", "true_false", "multiple_answers"})


def strings(value: Any, field: str = "") -> list[tuple[str, str]]:
    """Every (field name, string) in a dumped question, for content checks."""
    if isinstance(value, str):
        return [(field, value)]
    if isinstance(value, dict):
        return [pair for k, v in value.items() for pair in strings(v, k)]
    if isinstance(value, list):
        return [pair for v in value for pair in strings(v, field)]
    return []


def unescaped_code_error(question: AnyQuestion) -> str | None:
    """Refuse HTML whose tags Canvas would silently drop."""
    for field, text in strings(question.model_dump()):
        if field not in HTML_FIELDS:
            continue
        unknown = sorted({t.name for t in iter_html_tags(text) if t.name and t.name not in KNOWN_TAGS})
        if unknown:
            return (
                f"❌ {field} contains <{unknown[0]}>, which Canvas would remove. If it is code, write "
                "&lt; and &gt; instead of < and >. Nothing was written."
            )
    return None


def plain(html: Any) -> str:
    return " ".join(strip_html_tags(str(html or "")).split())


def unanswered_brackets(question: AnyQuestion) -> list[str]:
    """[names] in a blanks question that have no answer. May be code (a[0]), so only a note."""
    if not isinstance(question, FillInMultipleBlanks | MultipleDropdowns):
        return []
    return sorted(set(BLANK_RE.findall(question.question_text)) - {a.blank_id for a in question.answers})


def _content(answer: dict[str, Any]) -> tuple[Any, ...]:
    """What identifies a stored answer, apart from correctness and feedback."""
    if answer.get("numerical_answer_type"):
        kind = answer["numerical_answer_type"]
        keys = {"exact_answer": ("exact", "margin"), "precision_answer": ("approximate", "precision")}.get(
            kind, ("start", "end"))
        return (kind, *(float(answer.get(k) or 0) for k in keys))
    if "left" in answer or "right" in answer:
        return ("match", answer.get("left") or "", answer.get("right") or "")
    html = answer.get("html")
    return (answer.get("blank_id") or "", plain(html) if html else (answer.get("text") or "").strip())


def _stored_form(sent: dict[str, Any]) -> dict[str, Any]:
    """A sent answer rewritten with the keys Canvas stores."""
    renames = {
        "answer_text": "text", "answer_html": "html", "answer_weight": "weight", "answer_match_left": "left",
        "answer_match_right": "right", "answer_exact": "exact", "answer_error_margin": "margin",
        "answer_range_start": "start", "answer_range_end": "end", "answer_approximate": "approximate",
        "answer_precision": "precision", "answer_comment": "comments", "answer_comment_html": "comments_html",
    }
    return {renames.get(k, k): v for k, v in sent.items()}


def _sent_answers(question: AnyQuestion) -> list[tuple[dict[str, Any], str | None, int | None]]:
    """(Canvas fields, feedback, explicit ID) per answer, before IDs are resolved."""
    if isinstance(question, TrueFalse):
        return [
            ({"answer_text": "True", "answer_weight": 100 if question.correct_answer else 0}, question.true_feedback, None),
            ({"answer_text": "False", "answer_weight": 0 if question.correct_answer else 100}, question.false_feedback, None),
        ]
    if isinstance(question, Matching):
        return [({"answer_match_left": p.left, "answer_match_right": p.right}, p.feedback, p.id) for p in question.pairs]
    rows: list[tuple[dict[str, Any], str | None, int | None]] = []
    for a in getattr(question, "answers", []):
        fields: dict[str, Any]
        if isinstance(a, Choice):
            fields = {"answer_html": a.html} if a.html else {"answer_text": a.text}
            fields["answer_weight"] = 100 if a.correct else 0
        elif isinstance(a, BlankAnswer):
            correct = a.correct if isinstance(a, DropdownChoice) else True
            fields = {"answer_text": a.text, "blank_id": a.blank_id, "answer_weight": 100 if correct else 0}
        elif isinstance(a, AcceptedAnswer):
            fields = {"answer_text": a.text, "answer_weight": 100}
        elif isinstance(a, ExactNumber):
            fields = {"numerical_answer_type": "exact_answer", "answer_exact": a.value, "answer_error_margin": a.margin}
        elif isinstance(a, NumberRange):
            fields = {"numerical_answer_type": "range_answer", "answer_range_start": a.start, "answer_range_end": a.end}
        else:
            fields = {"numerical_answer_type": "precision_answer", "answer_approximate": a.value, "answer_precision": a.digits}
        rows.append((fields, a.feedback, a.id))
    return rows


def to_canvas(question: AnyQuestion, current: dict[str, Any] | None = None) -> tuple[dict[str, Any], str | None]:
    """The complete ``question[...]`` payload, or an error.

    ``current`` is the stored question on update: answers that are unchanged
    (or name an ``id``) keep their ID, and feedback the caller left out is kept.
    """
    rows = _sent_answers(question)
    stored = [a for a in (current or {}).get("answers") or [] if isinstance(a, dict)]
    by_id = {a["id"]: a for a in stored if a.get("id") is not None}

    explicit = [row_id for _, _, row_id in rows if row_id is not None]
    if explicit and current is None:
        return {}, "❌ Answer IDs are only for updating a question; leave id out when creating. Nothing was written."
    unknown = [i for i in explicit if i not in by_id]
    if unknown:
        return {}, f"❌ This question has no answer with ID {unknown[0]}. Nothing was written."
    if len(set(explicit)) != len(explicit):
        return {}, "❌ Two answers use the same id. Nothing was written."

    free = {i: a for i, a in by_id.items() if i not in set(explicit)}
    answers = []
    for fields, feedback, row_id in rows:
        if row_id is None:
            content = _content(_stored_form(fields))
            row_id = next((i for i, a in free.items() if _content(a) == content), None)
            if row_id is not None:
                del free[row_id]
        old = by_id.get(row_id, {}) if row_id is not None else {}
        answer = dict(fields)
        if row_id is not None:
            answer["id"] = row_id
        if feedback is None:
            answer["answer_comment"] = old.get("comments") or ""
            answer["answer_comment_html"] = old.get("comments_html") or ""
        else:
            answer["answer_comment"], answer["answer_comment_html"] = "", feedback
        answers.append(answer)

    payload: dict[str, Any] = {
        "question_type": f"{question.question_type}_question",
        "question_text": question.question_text,
        "question_name": question.name if question.name is not None else (current or {}).get("question_name") or "Question",
        "points_possible": getattr(question, "points", 0),
        "answers": answers,
    }
    for ours, theirs in (("correct_feedback", "correct_comments"), ("incorrect_feedback", "incorrect_comments"),
                         ("general_feedback", "neutral_comments")):
        value = getattr(question, ours)
        if value is None:
            payload[theirs] = (current or {}).get(theirs) or ""
            payload[f"{theirs}_html"] = (current or {}).get(f"{theirs}_html") or ""
        else:
            payload[theirs], payload[f"{theirs}_html"] = "", value

    if isinstance(question, Matching):
        match_ids = {m.get("text"): m.get("match_id") for m in (current or {}).get("matches") or [] if isinstance(m, dict)}
        for answer in answers:
            if match_ids.get(answer["answer_match_right"]):
                answer["match_id"] = match_ids[answer["answer_match_right"]]
            left_html = by_id.get(answer.get("id"), {}).get("left_html")
            if left_html and by_id[answer["id"]].get("left") == answer["answer_match_left"]:
                answer["answer_match_left_html"] = left_html
        payload["matching_answer_incorrect_matches"] = "\n".join(question.distractors)
    return payload, None


def _feedback(record: dict[str, Any], key: str) -> str:
    return plain(record.get(f"{key}_html")) or (record.get(key) or "").strip()


def stored_view(question: dict[str, Any]) -> dict[str, Any]:
    """The parts of a stored question these tools set, in comparable form."""
    answers = [a for a in question.get("answers") or [] if isinstance(a, dict)]
    matching = question.get("question_type") == "matching_question"
    return {
        "question_type": question.get("question_type"),
        "question_text": plain(question.get("question_text")),
        "name": (question.get("question_name") or "").strip() or "Question",
        "points": float(question.get("points_possible") or 0),
        "correct_feedback": _feedback(question, "correct_comments"),
        "incorrect_feedback": _feedback(question, "incorrect_comments"),
        "general_feedback": _feedback(question, "neutral_comments"),
        "answers": [_content(a) for a in answers],
        "correct_answers": None if matching else [float(a.get("weight", 100) or 0) for a in answers],
        "answer_feedback": [_feedback(a, "comments") for a in answers],
        "distractors": sorted((question.get("matching_answer_incorrect_matches") or "").split("\n")) if matching else None,
    }


def sent_view(payload: dict[str, Any]) -> dict[str, Any]:
    """:func:`stored_view` of what Canvas should hold after the payload is saved."""
    return stored_view({**payload, "answers": [_stored_form(a) for a in payload["answers"]]})


def differences(sent: dict[str, Any], stored: dict[str, Any]) -> list[str]:
    return [field for field, value in sent.items() if value != stored.get(field)]
