"""Typed New Quizzes questions and their mapping to the quiz service's items.

New Quizzes is a separate service behind ``/api/quiz/v1``. Its docs say the
caller makes up every ID inside a question, and it stores many wrong shapes
without an error, so callers here never supply raw Canvas keys or new IDs and
every cross-reference is built by this module.

Facts that shape the mapping. The question field names come from Canvas's docs;
the behaviours marked * are reports by other projects, the rest was checked on
a real Canvas on 2026-12-15:

- An update replaces the nested parts of a question (answers, key, feedback)
  whole, so everything that should stay is sent again. One project saw old
  answers left behind as blank ones*; reading back after a save catches that.
- All seven types, their answers and HTML come back exactly as sent.
- Some replies use camelCase for a few keys (``itemBody``) and some snake_case*.
- Question text is sanitized, but answer HTML is stored exactly as sent*, so
  scripts and event handlers are refused here.
- Course images come back with a link that expires, and the real one in
  ``data-old-link``*. Sending the expiring link back would break the image.
- Matching prompts and answers are plain text: Canvas shows tags literally*.
- Numbers in numerical answers are strings, and a precise answer needs at
  least as many decimals as its precision*.
"""

import copy
import re
import uuid
from decimal import Decimal, InvalidOperation
from html import escape
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from .html import iter_html_tags, unescape_html
from .quiz_question_schema import (
    _LINKED,
    _THEME_END,
    _THEME_START,
    HTML_FIELDS,
    Feedback,
    Text,
    _no_duplicates,
    _Strict,
    html_problem,
    shows_something,
    strings,
    visible,
)
from .untrusted_content import fence_untrusted_inline

OptionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
PlainText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000)]


def _exact(value: Decimal) -> Decimal:
    """Decimal arithmetic keeps 28 digits; the size limit stops 1e1000000 from becoming a million characters."""
    if len(value.as_tuple().digits) > 28 or (value and abs(value.adjusted()) > 60):
        raise ValueError("use at most 28 significant digits, and a size between 1e-60 and 1e60")
    return value


# Exact, unlike a float: 9223372036854775807 would be saved as ...776000.
Number = Annotated[Decimal, Field(allow_inf_nan=False), AfterValidator(_exact)]
Calculator = Literal["none", "basic", "scientific"]


class _Option(_Strict):
    text: Text | None = None
    html: Text | None = None
    id: OptionId | None = None

    @model_validator(mode="after")
    def _one_content(self) -> "_Option":
        if bool((self.text or "").strip()) == bool((self.html or "").strip()):
            raise ValueError("each answer needs text or html, and not both")
        return self


class NewChoice(_Option):
    correct: bool
    feedback: Feedback | None = None


class OrderedItem(_Option):
    pass


class NewMatchPair(_Strict):
    left: PlainText
    right: PlainText
    id: OptionId | None = None


class NewExactNumber(_Strict):
    kind: Literal["exact"]
    value: Number
    margin: Annotated[Number, Field(ge=0)] = Decimal(0)
    margin_type: Literal["absolute", "percent"] = "absolute"


class NewNumberRange(_Strict):
    kind: Literal["range"]
    start: Number
    end: Number

    @model_validator(mode="after")
    def _ordered(self) -> "NewNumberRange":
        if self.start > self.end:
            raise ValueError("range start must not be greater than end")
        return self


class NewPreciseNumber(_Strict):
    kind: Literal["precision"]
    value: Number
    digits: Annotated[int, Field(ge=1, le=16)]
    digits_type: Literal["significant", "decimals"] = "significant"


NewNumericalAnswer = Annotated[NewExactNumber | NewNumberRange | NewPreciseNumber, Field(discriminator="kind")]


class _NewQuestion(_Strict):
    question_text: Text
    points: Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)]
    title: Annotated[str, Field(max_length=255)] | None = Field(default=None, description="Students don't see it")
    correct_feedback: Feedback | None = None
    incorrect_feedback: Feedback | None = None
    general_feedback: Feedback | None = None
    calculator: Calculator | None = None


def _check_choices(answers: list[NewChoice]) -> None:
    _no_duplicates([(a.text or a.html or "").strip() for a in answers], "answers")


class NewMultipleChoice(_NewQuestion):
    question_type: Literal["multiple_choice"]
    answers: Annotated[list[NewChoice], Field(min_length=2, max_length=20)]
    shuffle_answers: bool | None = None

    @model_validator(mode="after")
    def _check(self) -> "NewMultipleChoice":
        if sum(a.correct for a in self.answers) != 1:
            raise ValueError("multiple_choice needs exactly one correct answer")
        _check_choices(self.answers)
        return self


class NewMultipleAnswers(_NewQuestion):
    question_type: Literal["multiple_answers"]
    answers: Annotated[list[NewChoice], Field(min_length=2, max_length=20)]
    shuffle_answers: bool | None = None
    partial_credit: bool | None = Field(
        default=None, description="Default true: wrong picks cancel right ones. False: all or nothing")

    @model_validator(mode="after")
    def _check(self) -> "NewMultipleAnswers":
        if not any(a.correct for a in self.answers):
            raise ValueError("multiple_answers needs at least one correct answer")
        _check_choices(self.answers)
        return self


class NewTrueFalse(_NewQuestion):
    question_type: Literal["true_false"]
    correct_answer: bool


class NewMatching(_NewQuestion):
    question_type: Literal["matching"]
    pairs: Annotated[list[NewMatchPair], Field(min_length=1, max_length=30)]
    distractors: Annotated[list[PlainText], Field(max_length=30)] | None = Field(
        default=None, description="Extra wrong options for the right side")
    partial_credit: bool | None = Field(default=None, description="Default true. False: all or nothing")

    @model_validator(mode="after")
    def _check(self) -> "NewMatching":
        _no_duplicates([p.left.strip() for p in self.pairs], "left sides")
        _no_duplicates(self.distractors or [], "distractors")
        if set(self.distractors or []) & {p.right for p in self.pairs}:
            raise ValueError("a distractor cannot equal a correct right side")
        options = {*(self.distractors or []), *(p.right for p in self.pairs)}
        if len({" ".join(o.split()) for o in options}) < len(options):
            raise ValueError("two options on the right side differ only by spaces")
        return self


class NewOrdering(_NewQuestion):
    question_type: Literal["ordering"]
    answers: Annotated[list[OrderedItem], Field(min_length=2, max_length=20)] = Field(
        description="In the correct order, first to last")
    top_label: Annotated[str, Field(max_length=255)] | None = None
    bottom_label: Annotated[str, Field(max_length=255)] | None = None

    @model_validator(mode="after")
    def _check(self) -> "NewOrdering":
        _no_duplicates([(a.text or a.html or "").strip() for a in self.answers], "answers")
        return self


class NewNumerical(_NewQuestion):
    question_type: Literal["numerical"]
    answers: Annotated[list[NewNumericalAnswer], Field(min_length=1, max_length=20)] = Field(
        description="Any one of these counts as correct")


class NewEssay(_NewQuestion):
    question_type: Literal["essay"]
    min_words: Annotated[int, Field(ge=0, le=100_000)] | None = Field(default=None, description="Needs max_words")
    max_words: Annotated[int, Field(ge=0, le=100_000)] | None = Field(default=None, description="0 removes the limit")
    grading_notes: Annotated[str, Field(max_length=16_384)] | None = Field(
        default=None, description="For graders; plain text")


NewQuizQuestionInput = Annotated[
    NewMultipleChoice | NewMultipleAnswers | NewTrueFalse | NewMatching | NewOrdering | NewNumerical | NewEssay,
    Field(discriminator="question_type"),
]
AnyNewQuestion = (
    NewMultipleChoice | NewMultipleAnswers | NewTrueFalse | NewMatching | NewOrdering | NewNumerical | NewEssay
)

SLUGS = {
    "multiple_choice": "choice", "multiple_answers": "multi-answer", "true_false": "true-false",
    "matching": "matching", "ordering": "ordering", "numerical": "numeric", "essay": "essay",
}
QUESTION_TYPES = {slug: name for name, slug in SLUGS.items()}

_FEEDBACK = (("correct_feedback", "correct"), ("incorrect_feedback", "incorrect"), ("general_feedback", "neutral"))
_CAMEL = {
    "itemBody": "item_body", "shuffleRules": "shuffle_rules", "toLock": "to_lock",
    "varyPointsByAnswer": "vary_points_by_answer",
}
_OLD_LINK = re.compile(r"""\s+data-old-link\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
# Links that stop working after minutes or hours: signed storage URLs.
_EXPIRING_LINK = re.compile(r"[?&]X-Amz-|//[^/]*inst-fs[^/]*/.*[?&]token=", re.IGNORECASE)
_URL_ATTRIBUTES = frozenset({"action", "background", "cite", "data", "formaction", "href", "longdesc", "poster", "src"})


# ---------------------------------------------------------------------------
# Reading what Canvas stores
# ---------------------------------------------------------------------------

def clean_html(html: Any) -> str:
    """HTML as its author wrote it: no school theme files, and lasting image links."""
    text = _THEME_END.sub("", _THEME_START.sub("", str(html or "")))
    out, cursor = [], 0
    for tag in iter_html_tags(text):
        old, link = tag.attributes.get("data-old-link"), tag.attributes.get(_LINKED.get(tag.name, ""))
        if tag.closing or old is None or link is None or not old.value:
            continue
        head = text[tag.start:link.start]
        quote = head[-1] if head[-1:] in ("'", '"') else ""
        value = old.value.replace(quote, escape(quote)) if quote else f'"{old.value}"'
        out += [text[cursor:tag.start], _OLD_LINK.sub("", head + value + text[link.end:tag.end])]
        cursor = tag.end
    return "".join([*out, text[cursor:]])


def _snake(value: Any) -> Any:
    if isinstance(value, dict):
        # A snake_case key wins over its camelCase twin.
        return {_CAMEL.get(k, k): _snake(v) for k, v in value.items() if _CAMEL.get(k, k) == k or _CAMEL[k] not in value}
    if isinstance(value, list):
        return [_snake(v) for v in value]
    return value


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _clean_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_strings(v) for v in value]
    return clean_html(value) if isinstance(value, str) else value


def clean_item(item: dict[str, Any]) -> dict[str, Any]:
    """A quiz item from Canvas in one spelling, with its HTML as the author wrote it."""
    cleaned: dict[str, Any] = _snake(copy.deepcopy(item))
    entry = _dict(cleaned.get("entry"))
    if cleaned.get("entry_type") != "Item":
        # Stimuli and item bank rows are only shown, so their exact shape doesn't
        # matter here; their links must not change on every read.
        cleaned["entry"] = _clean_strings(cleaned.get("entry"))
        return cleaned
    if entry.get("item_body"):
        entry["item_body"] = clean_html(entry["item_body"])
    for key in ("feedback", "answer_feedback"):
        if isinstance(entry.get(key), dict):
            entry[key] = {k: clean_html(v) if isinstance(v, str) else v for k, v in entry[key].items()}
    if entry.get("interaction_type_slug") in ("choice", "multi-answer", "ordering"):
        for choice in stored_choices(entry):
            if isinstance(choice.get("item_body"), str):
                choice["item_body"] = clean_html(choice["item_body"])
    return cleaned


def shown_id(value: Any) -> str:
    """An ID from inside a question. Whoever wrote the question made it up, so odd ones are fenced."""
    text = str(value)
    return text if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", text) else fence_untrusted_inline(" ".join(text.split()), "answer ID")


def stored_choices(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """The choices of a choice, multi-answer or ordering question, in stored order."""
    raw = _dict(entry.get("interaction_data")).get("choices")
    rows = list(raw.values()) if isinstance(raw, dict) else raw if isinstance(raw, list) else []
    choices = [c for c in rows if isinstance(c, dict)]
    if all(isinstance(c.get("position"), int) for c in choices):
        choices.sort(key=lambda c: c["position"])
    return choices


def answer_ids(item: dict[str, Any]) -> set[str]:
    """IDs of the answers or pairs of a question that has them."""
    entry = _dict(item.get("entry"))
    pairs = _rows(_dict(entry.get("interaction_data")).get("questions"))
    return {str(row.get("id")) for row in [*stored_choices(entry), *pairs]}


def question_type(item: dict[str, Any]) -> str:
    """Our name for the item's type, or Canvas's own when these tools don't cover it."""
    if item.get("entry_type") != "Item":
        return str(item.get("entry_type") or "unknown")
    slug = str(_dict(item.get("entry")).get("interaction_type_slug") or "unknown")
    return QUESTION_TYPES.get(slug, slug)


def edit_refusal(item: dict[str, Any]) -> str | None:
    """Why these tools must not edit the item, or None."""
    entry = _dict(item.get("entry"))
    if item.get("entry_type") != "Item":
        kind = {"Stimulus": "a stimulus", "Bank": "an item bank", "BankEntry": "an item bank question"}
        return f"it is {kind.get(str(item.get('entry_type')), 'not a plain question')}, which Canvas's API can only read"
    if item.get("status") == "immutable":
        return "Canvas has locked it, usually because a student has answered it"
    if item.get("entry_editable") is False:
        return "Canvas says you can't edit it here, for example because it lives in an item bank"
    if entry.get("interaction_type_slug") not in QUESTION_TYPES:
        return f"these tools don't cover its type ({question_type(item)})"
    if entry.get("scoring_algorithm") == "VaryPointsByAnswer":
        return "it gives different points per answer, which these tools don't cover"
    return None


def _number(value: Decimal) -> str:
    """A number as Canvas wants it: a plain decimal string, never ``1e-07`` or ``5.0``."""
    return format((value + 0).normalize(), "f")


def _precise(answer: NewPreciseNumber) -> str:
    """The value with the zeros Canvas needs: 3.1 to 2 decimals is ``3.10``."""
    number = Decimal(_number(answer.value))
    decimals = answer.digits
    if answer.digits_type == "significant":
        decimals -= (number.adjusted() if number else 0) + 1
    exponent = number.as_tuple().exponent
    have = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    return f"{number:.{max(decimals, have, 0)}f}"


def _as_number(value: Any) -> Any:
    try:
        return Decimal(str(value)).normalize()
    except InvalidOperation:
        return str(value)  # 1.2*10^5, which Canvas's editor allows


def _numeric_key(answer: dict[str, Any]) -> tuple[Any, ...]:
    kind = answer.get("type")
    if kind == "withinARange":
        return (kind, _as_number(answer.get("start")), _as_number(answer.get("end")))
    if kind == "marginOfError":
        return (kind, _as_number(answer.get("value")), _as_number(answer.get("margin")), answer.get("margin_type"))
    if kind == "preciseResponse":
        return (kind, _as_number(answer.get("value")), _as_number(answer.get("precision")), answer.get("precision_type"))
    return (kind, _as_number(answer.get("value")))


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def stored_distractors(entry: dict[str, Any]) -> list[str]:
    """The extra wrong options of a matching question: shown answers that no prompt uses."""
    answers = _dict(entry.get("interaction_data")).get("answers")
    scoring = _dict(entry.get("scoring_data"))
    used = list(_dict(scoring.get("value")).values())
    found = [a for a in answers if isinstance(a, str) and a not in used] if isinstance(answers, list) else []
    listed = _dict(scoring.get("edit_data")).get("distractors")  # the same options in the author's order
    return listed if isinstance(listed, list) and sorted(map(str, listed)) == sorted(found) else found


def word_limits(entry: dict[str, Any]) -> tuple[int, int] | None:
    data = _dict(entry.get("interaction_data"))
    if not data.get("word_limit_enabled"):
        return None
    try:
        return int(data.get("word_limit_min") or 0), int(data.get("word_limit_max") or 0)
    except (TypeError, ValueError):
        return None


def item_view(item: dict[str, Any]) -> dict[str, Any]:
    """The parts of a question these tools set, in a form that can be compared."""
    entry = _dict(item.get("entry"))
    slug = entry.get("interaction_type_slug")
    data, scoring = _dict(entry.get("interaction_data")), _dict(entry.get("scoring_data"))
    properties, value = _dict(entry.get("properties")), scoring.get("value")
    feedback = _dict(entry.get("feedback"))
    view: dict[str, Any] = {
        "question_type": slug,
        "question_text": visible(entry.get("item_body")),
        "title": (entry.get("title") or "").strip(),
        "points": float(item.get("points_possible") or 0),
        "calculator": entry.get("calculator_type") or "none",
        "grading": entry.get("scoring_algorithm"),
        **{ours: visible(feedback.get(theirs)) for ours, theirs in _FEEDBACK},
    }
    if slug in ("choice", "multi-answer"):
        view["answers"] = [(c.get("id"), visible(c.get("item_body"))) for c in stored_choices(entry)]
        view["correct_answers"] = sorted(map(str, value)) if isinstance(value, list) else [str(value)]
        view["answer_feedback"] = {
            k: visible(v) for k, v in _dict(entry.get("answer_feedback")).items() if visible(v) != visible("")
        }
        rules = _dict(_dict(properties.get("shuffle_rules")).get("choices"))
        view["shuffle_answers"] = bool(rules.get("shuffled"))
        view["answers kept in place"] = sorted(rules.get("to_lock") or [], key=str)
    elif slug == "true-false":
        view["correct_answers"] = [value]
    elif slug == "matching":
        rights = _dict(value)
        view["answers"] = sorted(
            ((str(q.get("id")), q.get("item_body"), rights.get(str(q.get("id")))) for q in _rows(data.get("questions"))),
            key=str)
        view["order of pairs"] = [str(q.get("id")) for q in _rows(data.get("questions"))]
        view["distractors"] = sorted(stored_distractors(entry))
    elif slug == "ordering":
        bodies = {str(c.get("id")): visible(c.get("item_body")) for c in stored_choices(entry)}
        order = value if isinstance(value, list) else []
        view["answers"] = [(str(i), bodies.get(str(i))) for i in order]
        view["number of answers"] = len(bodies)
        for label in ("top_label", "bottom_label"):
            view[label] = (properties.get(label) or "") if properties.get("include_labels") else ""
    elif slug == "numeric":
        view["answers"] = [_numeric_key(a) for a in _rows(value)]
    elif slug == "essay":
        view["word limit"] = word_limits(entry)
        view["grading_notes"] = str(value or "").strip()
    return view


def differences(new: dict[str, Any], old: dict[str, Any]) -> list[str]:
    names = {"grading": "partial_credit"}
    return [names.get(field, field) for field, value in new.items() if value != old.get(field)]


def formatting_changes(new: dict[str, Any], old: dict[str, Any]) -> list[str]:
    """Fields whose HTML differs, for edits that read the same: bold, or indentation in code."""
    def raw(item: dict[str, Any]) -> dict[str, Any]:
        entry = _dict(item.get("entry"))
        feedback = _dict(entry.get("feedback"))
        html = entry.get("interaction_type_slug") in ("choice", "multi-answer", "ordering")
        return {
            "question_text": entry.get("item_body") or "",
            **{ours: feedback.get(theirs) or "" for ours, theirs in _FEEDBACK},
            "answers": sorted((str(c.get("id")), c.get("item_body") or "") for c in stored_choices(entry)) if html else [],
            "answer_feedback": {k: v for k, v in _dict(entry.get("answer_feedback")).items() if v},
        }

    new_raw, old_raw = raw(new), raw(old)
    return [field for field in new_raw if new_raw[field] != old_raw[field]]


# ---------------------------------------------------------------------------
# Building what Canvas should store
# ---------------------------------------------------------------------------

# A tag that our tokenizer and a browser can only read the same way. Browsers
# treat just these five characters as space, end a closing tag at its first ">"
# and take everything inside an iframe as text; a tag that relies on any other
# reading could hide an event handler.
_SPACE = r"[ \t\n\r\f]"
_PLAIN_TAG = re.compile(
    rf"""</[a-z][a-z0-9-]*{_SPACE}*>|<[a-z][a-z0-9-]*"""
    rf"""(?:{_SPACE}+[a-z_][a-z0-9_:.-]*(?:{_SPACE}*={_SPACE}*(?:"[^"]*"|'[^']*'|[^ \t\n\r\f"'=<>`]+))?)*{_SPACE}*/?>""",
    re.IGNORECASE | re.ASCII,
)


def link_problem(html: str) -> str | None:
    """Why a link or attribute in this HTML must not be saved, or None.

    The quiz service stores answer HTML as sent, so unlike page or question
    text nothing else removes a script there before students open it.
    """
    in_iframe = False
    for tag in iter_html_tags(html):
        if not _PLAIN_TAG.fullmatch(html, tag.start, tag.end):
            return f"contains <{tag.name}> written in a way browsers may read differently. Write the tag plainly."
        if in_iframe and not (tag.closing and tag.name == "iframe"):
            return "contains a tag inside an <iframe>, which browsers never show. Remove it."
        if tag.name == "iframe":
            in_iframe = not tag.closing
        for name, attribute in tag.attributes.items():
            if name.startswith("on") or name == "srcdoc":
                return f"contains the script attribute {name}. Remove it."
            if name not in _URL_ATTRIBUTES and not name.endswith(":href"):
                continue
            url = re.sub(r"[\x00-\x20]+", "", unescape_html(attribute.value)).lower()
            image = tag.name == "img" and re.match(r"data:image/(?:png|jpe?g|gif|webp)[;,]", url)
            if url.startswith(("javascript:", "vbscript:", "data:")) and not image:
                return f"contains a {url.partition(':')[0]}: link, which can run code. Remove it."
            if _EXPIRING_LINK.search(unescape_html(attribute.value)):
                return (
                    "contains a temporary file link that stops working within hours. Use the file's normal Canvas "
                    "link (/courses/.../files/...)."
                )
    return None


def question_html_error(question: AnyNewQuestion) -> str | None:
    """Refuse HTML that Canvas would change, or that students' browsers would run."""
    for field, text in strings(question.model_dump()):
        if field not in HTML_FIELDS:
            continue
        if problem := html_problem(text) or link_problem(text):
            return f"❌ {field} {problem} Nothing was written."
        if field in ("question_text", "html") and not shows_something(text):
            return f"❌ {field} shows nothing to students. Nothing was written."
    return None


def _new_id() -> str:
    return str(uuid.uuid4())


def _option_html(option: _Option) -> str:
    if option.html:
        return option.html
    # HTML shows a run of spaces as one, which would make "[   42]" and "[ 42]"
    # the same answer and flatten indented code.
    text = re.sub(r"(?m)^ | (?= )", "&nbsp;", escape((option.text or "").expandtabs(4), quote=False))
    return f"<p>{text}</p>".replace("\n", "<br>")


def _match_ids(
    rows: list[tuple[str | None, Any]], stored: list[tuple[str, Any]], what: str, creating: bool
) -> tuple[list[str], set[str], str | None]:
    """(ID per row, IDs given by elimination, error).

    ``rows`` and ``stored`` pair an ID with what a reader sees. On update an
    unchanged row keeps its ID, a reworded one takes over a free ID, and an
    added one gets a new ID. Stored IDs that no row uses are removed.
    """
    explicit = [i for i, _ in rows if i is not None]
    if creating:
        if explicit:
            return [], set(), "❌ IDs are only for updating a question; leave id out when creating. Nothing was written."
        return [_new_id() for _ in rows], set(), None
    known = {i for i, _ in stored}
    if unknown := [i for i in explicit if i not in known]:
        return [], set(), f"❌ This question has no {what} with ID {unknown[0]}. Nothing was written."
    if len(set(explicit)) != len(explicit):
        return [], set(), f"❌ Two {what}s use the same id. Nothing was written."
    free = [(i, key) for i, key in stored if i not in set(explicit)]
    ids = [i for i, _ in rows]
    for index, (row_id, key) in enumerate(rows):
        if row_id is not None:
            continue
        same = [i for i, stored_key in free if stored_key == key]
        if len(same) > 1:
            return [], set(), (
                f"❌ Two stored {what}s look the same apart from formatting, so it isn't clear which is which. "
                f"Pass each {what}'s id. Nothing was written."
            )
        if same:
            ids[index] = same[0]
            free = [pair for pair in free if pair[0] != same[0]]
    guessed = set()
    for index, found in enumerate(ids):
        if found is None and free:
            ids[index] = free.pop(0)[0]
            guessed.add(ids[index])
        elif found is None:
            ids[index] = _new_id()
    return [i for i in ids if i is not None], {i for i in guessed if i is not None}, None


Parts = dict[str, Any]


def _choice_parts(
    question: NewMultipleChoice | NewMultipleAnswers, old: dict[str, Any], creating: bool
) -> tuple[Parts, str | None]:
    stored = stored_choices(old)
    bodies = [_option_html(a) for a in question.answers]
    ids, guessed, error = _match_ids(
        [(a.id, visible(body)) for a, body in zip(question.answers, bodies, strict=True)],
        [(str(c.get("id")), visible(c.get("item_body"))) for c in stored], "answer", creating,
    )
    if error:
        return {}, error

    kept = {k: v for k, v in _dict(old.get("answer_feedback")).items() if v}
    feedback = {}
    for answer, answer_id in zip(question.answers, ids, strict=True):
        if answer.feedback is None and answer_id in kept:
            if answer_id in guessed:
                return {}, (
                    f"❌ A reworded answer may be the stored answer {shown_id(answer_id)}, which has its own feedback. "
                    "Pass that answer's id, or its feedback. Nothing was written."
                )
            feedback[answer_id] = kept[answer_id]
        elif answer.feedback or answer_id in kept:
            feedback[answer_id] = answer.feedback  # "" clears what Canvas has

    properties = copy.deepcopy(_dict(old.get("properties")))
    rules = _dict(_dict(properties.get("shuffle_rules")).get("choices"))
    # to_lock holds places, not IDs, so follow the answers that were locked.
    locked = {str(stored[i].get("id")) for i in rules.get("to_lock") or [] if isinstance(i, int) and i < len(stored)}
    shuffle = question.shuffle_answers if question.shuffle_answers is not None else bool(rules.get("shuffled"))
    properties["shuffle_rules"] = {
        **_dict(properties.get("shuffle_rules")),
        "choices": {**rules, "to_lock": [n for n, i in enumerate(ids) if i in locked], "shuffled": shuffle},
    }
    by_id = {str(c.get("id")): c for c in stored}
    correct = [i for a, i in zip(question.answers, ids, strict=True) if a.correct]
    parts: Parts = {
        "interaction_data": {
            **_dict(old.get("interaction_data")),
            "choices": [
                {**by_id.get(i, {}), "id": i, "position": n, "item_body": body}
                for n, (i, body) in enumerate(zip(ids, bodies, strict=True), start=1)
            ],
        },
        "properties": properties,
    }
    if isinstance(question, NewMultipleChoice):
        properties["vary_points_by_answer"] = False
        parts |= {"scoring_data": {"value": correct[0]}, "scoring_algorithm": "Equivalence"}
    else:
        partial = question.partial_credit
        if partial is None:
            partial = old.get("scoring_algorithm") != "AllOrNothing"
        parts |= {"scoring_data": {"value": correct}, "scoring_algorithm": "PartialScore" if partial else "AllOrNothing"}
    if feedback:
        parts["answer_feedback"] = feedback
    return parts, None


def _matching_parts(question: NewMatching, old: dict[str, Any], creating: bool) -> tuple[Parts, str | None]:
    data = _dict(old.get("interaction_data"))
    ids, _, error = _match_ids(
        [(p.id, p.left.strip()) for p in question.pairs],
        [(str(q.get("id")), str(q.get("item_body") or "").strip()) for q in _rows(data.get("questions"))], "pair", creating,
    )
    if error:
        return {}, error
    distractors = question.distractors
    if distractors is None:
        # A kept option that now reads like a right answer would be a second, wrong copy of it.
        rights = {" ".join(p.right.split()) for p in question.pairs}
        distractors = [d for d in stored_distractors(old) if " ".join(d.split()) not in rights]
    partial = question.partial_credit
    if partial is None:
        partial = old.get("scoring_algorithm") != "DeepEquals"
    rows = list(zip(ids, question.pairs, strict=True))
    return {
        "interaction_data": {
            **data,
            # Alphabetical, so the order doesn't give the matches away.
            "answers": sorted({p.right for p in question.pairs} | set(distractors), key=lambda a: (a.casefold(), a)),
            "questions": [{"id": i, "item_body": p.left} for i, p in rows],
        },
        "properties": _dict(old.get("properties")) or {"shuffle_rules": {"questions": {"shuffled": False}}},
        "scoring_data": {
            "value": {i: p.right for i, p in rows},
            "edit_data": {
                "matches": [{"question_id": i, "question_body": p.left, "answer_body": p.right} for i, p in rows],
                "distractors": distractors,
            },
        },
        "scoring_algorithm": "PartialDeep" if partial else "DeepEquals",
    }, None


def _ordering_parts(question: NewOrdering, old: dict[str, Any], creating: bool) -> tuple[Parts, str | None]:
    bodies = [_option_html(a) for a in question.answers]
    stored = stored_choices(old)
    ids, _, error = _match_ids(
        [(a.id, visible(body)) for a, body in zip(question.answers, bodies, strict=True)],
        [(str(c.get("id")), visible(c.get("item_body"))) for c in stored], "answer", creating,
    )
    if error:
        return {}, error
    if ids == sorted(ids) and ids != [str(i) for i in _listed(_dict(old.get("scoring_data")).get("value"))]:
        # The choices are sent sorted by ID, and that must not be the answer. IDs
        # mean nothing before a student answers, so another one is as good.
        ids = [*ids[1:], ids[0]]
    by_id = {str(c.get("id")): c for c in stored}
    choices = {i: {**by_id.get(i, {}), "id": i, "item_body": body} for i, body in zip(ids, bodies, strict=True)}
    properties = _dict(old.get("properties"))
    labels = {}
    for name in ("top_label", "bottom_label"):
        given, had = getattr(question, name), properties.get(name) if properties.get("include_labels") else ""
        labels[name] = given if given is not None else had or ""
    return {
        "interaction_data": {**_dict(old.get("interaction_data")), "choices": {i: choices[i] for i in sorted(choices)}},
        "properties": {
            "display_answers_paragraph": False, **properties, **labels,
            "include_labels": any(labels.values()), "shuffle_rules": None,
        },
        "scoring_data": {"value": ids},
        "scoring_algorithm": "DeepEquals",
    }, None


def _numerical_parts(question: NewNumerical, old: dict[str, Any]) -> Parts:
    free = {str(a.get("id")): _numeric_key(a) for a in _rows(_dict(old.get("scoring_data")).get("value"))}
    rows = []
    for answer in question.answers:
        row: dict[str, Any]
        if isinstance(answer, NewNumberRange):
            row = {"type": "withinARange", "start": _number(answer.start), "end": _number(answer.end)}
        elif isinstance(answer, NewPreciseNumber):
            row = {
                "type": "preciseResponse", "value": _precise(answer), "precision": str(answer.digits),
                "precision_type": "decimals" if answer.digits_type == "decimals" else "significantDigits",
            }
        elif answer.margin:
            row = {
                "type": "marginOfError", "value": _number(answer.value), "margin": _number(answer.margin),
                "margin_type": answer.margin_type,
            }
        else:
            row = {"type": "exactResponse", "value": _number(answer.value)}
        same = next((i for i, key in free.items() if key == _numeric_key(row)), None)
        if same is not None:
            del free[same]
        rows.append({"id": same or _new_id(), **row})
    return {
        "interaction_data": _dict(old.get("interaction_data")), "properties": _dict(old.get("properties")),
        "scoring_data": {"value": rows}, "scoring_algorithm": "Numeric",
    }


def _essay_parts(question: NewEssay, old: dict[str, Any]) -> tuple[Parts, str | None]:
    had = word_limits(old) or (0, 0)
    low = question.min_words if question.min_words is not None else had[0]
    high = question.max_words if question.max_words is not None else had[1]
    if question.max_words == 0 and question.min_words is None:
        low = 0
    if low and not high:
        return {}, "❌ min_words needs max_words: Canvas only has a word limit with both. Nothing was written."
    if low > high:
        return {}, "❌ min_words must not be greater than max_words. Nothing was written."
    data = {
        "rce": True, "essay": None, "word_count": False, "file_upload": False, "spell_check": True,
        **_dict(old.get("interaction_data")), "word_limit_enabled": bool(high),
    }
    properties = copy.deepcopy(_dict(old.get("properties")))
    added = bool(high) and word_limits(old) is None
    if high:
        data |= {"word_limit_min": str(low), "word_limit_max": str(high)}
    if added:
        data["word_count"] = True
    # Canvas keeps its own copy of these settings here; stale ones would disagree.
    for key, value in (("word_limit", bool(high)), ("word_limit_min", low), ("word_limit_max", high)):
        if key in properties:
            properties[key] = value
    if added and "show_word_count" in properties:
        properties["show_word_count"] = True
    notes = question.grading_notes
    if notes is None:
        notes = _dict(old.get("scoring_data")).get("value") or ""
    return {
        "interaction_data": data, "properties": properties, "scoring_data": {"value": notes}, "scoring_algorithm": "None",
    }, None


def to_item(question: AnyNewQuestion, current: dict[str, Any] | None = None) -> tuple[dict[str, Any], str | None]:
    """The complete ``item`` payload, or an error.

    ``current`` is the stored item (from :func:`clean_item`) on update. What
    the caller left out is taken from it and sent again: Canvas replaces the
    nested parts of a question whole.
    """
    old = _dict((current or {}).get("entry"))
    creating = current is None
    parts: Parts
    error: str | None = None
    if isinstance(question, NewMultipleChoice | NewMultipleAnswers):
        parts, error = _choice_parts(question, old, creating)
    elif isinstance(question, NewMatching):
        parts, error = _matching_parts(question, old, creating)
    elif isinstance(question, NewOrdering):
        parts, error = _ordering_parts(question, old, creating)
    elif isinstance(question, NewNumerical):
        parts = _numerical_parts(question, old)
    elif isinstance(question, NewEssay):
        parts, error = _essay_parts(question, old)
    else:
        labels = {k: v for k, v in _dict(old.get("interaction_data")).items() if k in ("true_choice", "false_choice")}
        parts = {
            "interaction_data": {"true_choice": "True", "false_choice": "False", **labels},
            "properties": _dict(old.get("properties")),
            "scoring_data": {"value": question.correct_answer}, "scoring_algorithm": "Equivalence",
        }
    if error:
        return {}, error

    entry: dict[str, Any] = {
        "item_body": question.question_text,
        "calculator_type": question.calculator or old.get("calculator_type") or "none",
        "interaction_type_slug": SLUGS[question.question_type],
        **parts,
    }
    if question.title is not None or old.get("title"):
        entry["title"] = question.title if question.title is not None else old["title"]
    stored_feedback = _dict(old.get("feedback"))
    feedback = {}
    for ours, theirs in _FEEDBACK:
        value = getattr(question, ours)
        if value is None:
            value = stored_feedback.get(theirs) or None
        if value or stored_feedback.get(theirs):
            feedback[theirs] = value
    if feedback:
        entry["feedback"] = feedback
    return {"entry_type": "Item", "points_possible": question.points, "entry": entry}, None
