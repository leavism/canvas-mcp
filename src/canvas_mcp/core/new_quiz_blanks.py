"""Fill-in-the-blank and categorization questions of New Quizzes.

Callers never see Canvas's IDs here. A blank is written as ``[name]`` in the
question text, and dropdown options, word bank words, categories and items are
identified by their text, so questions are compared by what they mean.

From Canvas's docs and real stored questions (read 2026-12-15):

- A blank is an empty ``<span id="blank_<uuid>">`` in the question text. Canvas
  keeps no names, so reading a question makes up [blank1], [blank2] and so on.
- ``working_item_body`` repeats the text with each answer in backticks, for
  Canvas's editor. A backtick anywhere else would be taken for a blank.
- Dropdown options, word bank words, categories and items are plain text:
  ``List<String>`` shows as written (checked in a preview on 2026-12-15).
- The scoring method belongs to each blank. Only "close enough" can ignore
  capitals.
- Categorization is documented as all or nothing. The editor also offers
  partial credit, which the docs don't describe, so those are only shown.
"""

import json
import re
from collections.abc import Callable
from html import escape
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .html import iter_html_tags, unescape_html
from .new_quiz_base import (
    Parts,
    PlainText,
    _dict,
    _listed,
    _new_id,
    _NewQuestion,
    _rows,
)
from .quiz_question_schema import BLANK_RE, BlankId, _no_duplicates, _Strict, visible


def _same_text(text: str) -> str:
    return " ".join(text.split())


def _no_lookalikes(texts: list[str], what: str) -> None:
    _no_duplicates([_same_text(t) for t in texts], what)


# ---------------------------------------------------------------------------
# What callers send
# ---------------------------------------------------------------------------

class _Blank(_Strict):
    name: BlankId = Field(description="Its [name] in question_text, without brackets")


class TextBlank(_Blank):
    """The student types the answer."""

    kind: Literal["text"]
    answers: Annotated[list[PlainText], Field(min_length=1, max_length=50)] = Field(
        description="Every accepted answer. Only match=exact takes more than one")
    match: Literal["exact", "close", "contains", "regex"] = Field(
        default="exact", description="All but close are case-sensitive, so list variants like int and Int")
    typos: Annotated[int, Field(ge=1, le=10)] | None = Field(
        default=None, description="With close: wrong letters allowed, default 1")
    ignore_case: bool | None = Field(default=None, description="With close: default true")
    example: PlainText | None = Field(default=None, description="With regex: an answer that matches")

    @model_validator(mode="after")
    def _check(self) -> "TextBlank":
        if self.match != "regex" and not all(a.isprintable() for a in self.answers):
            raise ValueError("an answer has a line break, tab or special space, which students can't type")
        if self.match == "exact":
            _no_duplicates(self.answers, "accepted answers")
        elif len(self.answers) > 1:
            raise ValueError(f"match={self.match} takes one answer; use match=exact to accept several")
        if self.match != "close" and (self.typos is not None or self.ignore_case is not None):
            raise ValueError("typos and ignore_case only work with match=close")
        if self.match == "close" and (self.typos or 1) >= len(self.answers[0]):
            raise ValueError("with match=close, typos must be fewer than the letters in the answer, or anything counts")
        if (self.match == "regex") != (self.example is not None):
            raise ValueError("match=regex needs an example answer, and only match=regex takes one")
        if self.match == "regex" and self.example is not None:
            # Only read, never run: some patterns take forever on a few letters.
            try:
                # (?<name>...) and \p{Lu} work in other regex engines, but Python can't read them.
                known = re.sub(r"\\[pP]\{\^?\w+\}", ".", re.sub(r"\(\?<(?![=!])", "(?P<", self.answers[0]))
                re.compile(known)
            except (re.error, OverflowError, RecursionError) as error:
                raise ValueError(f"the regex can't be read: {error}") from None
        return self


class DropdownBlank(_Blank):
    kind: Literal["dropdown"]
    choices: Annotated[list[PlainText], Field(min_length=2, max_length=20)]
    answer: PlainText = Field(description="The right one of choices")
    shuffle: bool | None = Field(default=None, description="Default true")

    @model_validator(mode="after")
    def _check(self) -> "DropdownBlank":
        _no_lookalikes(self.choices, "choices")
        if self.answer not in self.choices:
            raise ValueError("answer must be one of choices")
        return self


class WordBankBlank(_Blank):
    """The student picks from one list of words shared by all word_bank blanks."""

    kind: Literal["word_bank"]
    answer: PlainText


AnyBlank = Annotated[TextBlank | DropdownBlank | WordBankBlank, Field(discriminator="kind")]


def _markers(html: str) -> tuple[list[tuple[int, int, str]], str]:
    """([name] markers in the text as (start, end, name), and everything inside tags)."""
    found, tags, cursor = [], [], 0
    for tag in [*iter_html_tags(html), None]:
        end = tag.start if tag else len(html)
        found += [(m.start(), m.end(), m.group(1)) for m in BLANK_RE.finditer(html, cursor, end)]
        if tag:
            tags.append(html[tag.start:tag.end])
            cursor = tag.end
    return found, "".join(tags)


class NewFillInTheBlank(_NewQuestion):
    """question_text marks each blank as [name]. Each blank is worth an equal share of the points."""

    question_type: Literal["fill_in_the_blank"]
    blanks: Annotated[list[AnyBlank], Field(min_length=1, max_length=30)]
    word_bank_extras: Annotated[list[PlainText], Field(max_length=50)] | None = Field(
        default=None, description="Wrong words for the word bank. On update, kept when left out; [] removes them")
    reuse_words: bool | None = Field(default=None, description="Let a word bank word be used more than once")

    @model_validator(mode="after")
    def _check(self) -> "NewFillInTheBlank":
        names = [b.name for b in self.blanks]
        _no_duplicates(names, "blank names")
        found, tags = _markers(self.question_text)
        in_text = [name for _, _, name in found]
        for name in names:
            if f"[{name}]" in tags:
                raise ValueError(f"[{name}] is inside an HTML tag; put it in the text")
            if in_text.count(name) != 1:
                problem = "doesn't appear in" if name not in in_text else "appears more than once in"
                raise ValueError(f"[{name}] {problem} question_text; every blank needs its own [name] there")
        shown = [b.example or b.answers[0] if isinstance(b, TextBlank) else b.answer for b in self.blanks]
        if "`" in unescape_html(self.question_text) or any("`" in text for text in shown):
            raise ValueError("Canvas uses backticks to mark blanks, so use <code> in question_text, and no backtick in an answer")
        words = [b.answer for b in self.blanks if isinstance(b, WordBankBlank)]
        if not words and (self.word_bank_extras or self.reuse_words is not None):
            raise ValueError("word_bank_extras and reuse_words need a blank of kind word_bank")
        _no_lookalikes([*dict.fromkeys(words), *(self.word_bank_extras or [])], "word bank words")
        return self


class NewCategory(_Strict):
    name: PlainText
    items: Annotated[list[PlainText], Field(min_length=1, max_length=30)] = Field(description="Items that belong here")


class NewCategorization(_NewQuestion):
    """Students sort items into categories."""

    question_type: Literal["categorization"]
    categories: Annotated[list[NewCategory], Field(min_length=1, max_length=10)]
    distractors: Annotated[list[PlainText], Field(max_length=30)] | None = Field(
        default=None, description="Items that belong in no category. On update, kept when left out; [] removes them")

    @model_validator(mode="after")
    def _check(self) -> "NewCategorization":
        _no_lookalikes([c.name for c in self.categories], "category names")
        items = [i for c in self.categories for i in c.items]
        _no_lookalikes([*items, *(self.distractors or [])], "items (each belongs in one place)")
        return self


def unanswered_markers(question: Any) -> list[str]:
    """[names] in the text that are no blank. May be code (a[0]), so only a note."""
    if not isinstance(question, NewFillInTheBlank):
        return []
    names = {b.name for b in question.blanks}
    return sorted({name for _, _, name in _markers(question.question_text)[0]} - names)


# ---------------------------------------------------------------------------
# Reading what Canvas stores
# ---------------------------------------------------------------------------

def _marked(entry: dict[str, Any]) -> tuple[str, list[str], list[str]] | None:
    """(question text with [names], the names, the stored blank IDs in text order)."""
    body = str(entry.get("item_body") or "")
    known = [str(b.get("id")) for b in _rows(_dict(entry.get("interaction_data")).get("blanks"))]
    tags = list(iter_html_tags(body))
    spans = []
    for n, tag in enumerate(tags):
        found = tag.attributes.get("id") if tag.name == "span" and not tag.closing else None
        blank_id = unescape_html(found.value).removeprefix("blank_") if found else None
        if blank_id in known:
            end = tags[n + 1] if n + 1 < len(tags) else None
            if end is None or end.name != "span" or not end.closing:
                return None
            spans.append((tag.start, end.end, blank_id))
    ids = [i for _, _, i in spans]
    if not ids or sorted(ids) != sorted(known):
        return None
    prefix = next(p for p in ("blank", "gap", "space", "_" * 20) if f"[{p}" not in body)
    names = [f"{prefix}{n}" for n in range(1, len(ids) + 1)]
    out, cursor = [], 0
    for (start, stop, _), name in zip(spans, names, strict=True):
        out += [body[cursor:start], f"[{name}]"]
        cursor = stop
    return "".join([*out, body[cursor:]]), names, ids


def shown_body(entry: dict[str, Any]) -> str:
    """The question text as a caller would write it."""
    marked = _marked(entry) if entry.get("interaction_type_slug") == "rich-fill-blank" else None
    return marked[0] if marked else str(entry.get("item_body") or "")


def _text_blank(scoring: dict[str, Any], algorithm: Any) -> dict[str, Any] | None:
    value = scoring.get("value")
    if algorithm == "TextInChoices" and isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return {"kind": "text", "answers": value, "match": "exact"}
    if not isinstance(value, str) or not value:
        return None
    if algorithm == "TextEquivalence":  # the editor's "exact match"
        return {"kind": "text", "answers": [value], "match": "exact"}
    if algorithm == "TextContainsAnswer":
        return {"kind": "text", "answers": [value], "match": "contains"}
    if algorithm == "TextRegex":
        return {"kind": "text", "answers": [value], "match": "regex", "example": str(scoring.get("blank_text") or "")}
    if algorithm == "TextCloseEnough" and str(scoring.get("edit_distance")).isdigit():
        return {
            "kind": "text", "answers": [value], "match": "close", "typos": int(scoring["edit_distance"]),
            "ignore_case": bool(scoring.get("ignore_case")),
        }
    return None


def _shuffle_rules(entry: dict[str, Any]) -> dict[str, Any]:
    """Per blank, by its number in the text: whether its options are shuffled."""
    return _dict(_dict(_dict(_dict(entry.get("properties")).get("shuffle_rules")).get("blanks")).get("children"))


def stored_blanks(entry: dict[str, Any]) -> dict[str, Any] | None:
    """``blanks``, ``word_bank_extras`` and ``reuse_words`` of a stored question, as a
    caller would send them, or None when it uses something these tools don't cover."""
    marked = _marked(entry)
    if marked is None:
        return None
    _, names, ids = marked
    data = _dict(entry.get("interaction_data"))
    blanks = {str(b.get("id")): b for b in _rows(data.get("blanks"))}
    scores = {str(s.get("id")): s for s in _rows(_dict(entry.get("scoring_data")).get("value"))}
    bank = {str(w.get("id")): str(w.get("item_body") or "") for w in _rows(data.get("word_bank_choices"))}
    if len(scores) != len(_rows(_dict(entry.get("scoring_data")).get("value"))):
        return None  # two keys for one blank
    rules = _shuffle_rules(entry)
    found, used = [], []
    for n, (name, blank_id) in enumerate(zip(names, ids, strict=True)):
        blank, score = blanks[blank_id], scores.get(blank_id, {})
        scoring, algorithm = _dict(score.get("scoring_data")), score.get("scoring_algorithm")
        row: dict[str, Any] | None = None
        if blank.get("answer_type") == "openEntry":
            row = _text_blank(scoring, algorithm)
        elif blank.get("answer_type") == "dropdown" and algorithm == "Equivalence":
            options = _rows(blank.get("choices"))
            if all(isinstance(c.get("position"), int) for c in options):
                options.sort(key=lambda c: c["position"])
            choices = {str(c.get("id")): str(c.get("item_body") or "") for c in options}
            if str(scoring.get("value")) in choices:
                shuffled = _dict(_dict(_dict(rules.get(str(n))).get("children")).get("choices")).get("shuffled")
                row = {
                    "kind": "dropdown", "choices": list(choices.values()), "answer": choices[str(scoring["value"])],
                    "shuffle": bool(shuffled),
                }
        elif blank.get("answer_type") == "wordbank" and algorithm == "TextEquivalence":
            word = bank.get(str(scoring.get("choice_id")))
            if word is not None and word == scoring.get("value"):
                row = {"kind": "word_bank", "answer": word}
                used.append(word)
        if row is None:
            return None
        found.append({"name": name, **row})
    result: dict[str, Any] = {"blanks": found}
    if used:
        result |= {
            "word_bank_extras": [w for w in bank.values() if w not in used],
            "reuse_words": bool(data.get("reuse_word_bank_choices")),
        }
    return result


def stored_categories(entry: dict[str, Any]) -> dict[str, Any] | None:
    """``categories`` and ``distractors`` of a stored question as a caller would send
    them, or None when the key doesn't fit or it isn't scored all or nothing."""
    data, scoring = _dict(entry.get("interaction_data")), _dict(entry.get("scoring_data"))
    names = {str(k): _dict(v).get("item_body") for k, v in _dict(data.get("categories")).items()}
    items = {str(k): _dict(v).get("item_body") for k, v in _dict(data.get("distractors")).items()}
    rows = {str(r.get("id")): r for r in _rows(scoring.get("value"))}
    order = [str(i) for i in _listed(data.get("category_order"))]
    # How Canvas stores partial credit isn't documented, so anything unusual here may be it.
    if set(scoring) != {"value", "score_method"} or len(rows) != len(_rows(scoring.get("value"))) or any(
        r.get("scoring_algorithm") != "AllOrNothing" or set(_dict(r.get("scoring_data"))) != {"value"} for r in rows.values()
    ):
        return None
    if scoring.get("score_method") != "all_or_nothing" or not names or set(rows) != set(names) or sorted(order) != sorted(names):
        return None
    placed: list[str] = []
    categories = []
    for category_id in order:
        ids = [str(i) for i in _listed(_dict(rows[category_id].get("scoring_data")).get("value"))]
        placed += ids
        categories.append({"name": names[category_id], "items": [items.get(i) for i in ids]})
    if len(set(placed)) != len(placed) or not set(placed) <= set(items):
        return None
    return {"categories": categories, "distractors": [text for i, text in items.items() if i not in placed]}


def uncovered(entry: dict[str, Any]) -> str | None:
    """Why a question of these two types can't be edited here, or None."""
    slug = entry.get("interaction_type_slug")
    if slug == "rich-fill-blank" and stored_blanks(entry) is None:
        return "its blanks are set up in a way these tools don't cover"
    if slug == "categorization" and stored_categories(entry) is None:
        return "it gives partial credit or has a key these tools don't cover"
    return None


def blanks_view(entry: dict[str, Any]) -> dict[str, Any]:
    """The parts of :func:`stored_blanks` to compare: in text order, without the made-up names."""
    stored = stored_blanks(entry)
    if stored is None:
        return {"question_text": visible(entry.get("item_body")), "blanks": json.dumps(entry, sort_keys=True, default=str)}
    marked = _marked(entry)
    text = marked[0] if marked else ""
    for number, blank in enumerate(stored["blanks"], start=1):
        text = text.replace(f"[{blank['name']}]", f"[blank {number}]")
    return {
        "question_text": visible(text),
        "blanks": [{k: v for k, v in b.items() if k != "name"} for b in stored["blanks"]],
        "word_bank_extras": sorted(stored.get("word_bank_extras", [])),
        "reuse_words": stored.get("reuse_words"),
    }


def categories_view(entry: dict[str, Any]) -> dict[str, Any]:
    stored = stored_categories(entry)
    if stored is None:
        return {"categories": json.dumps(entry, sort_keys=True, default=str)}
    return {
        "categories": [(c["name"], sorted(map(str, c["items"]))) for c in stored["categories"]],
        "distractors": sorted(map(str, stored["distractors"])),
    }


# ---------------------------------------------------------------------------
# Building what Canvas should store
# ---------------------------------------------------------------------------

class _Ids:
    """IDs by text: a text that is already stored keeps its ID."""

    def __init__(self, stored: dict[str, Any]) -> None:
        self.by_text = {str(_dict(row).get("item_body")): str(key) for key, row in stored.items()}

    def get(self, text: str) -> str:
        return self.by_text.setdefault(text, _new_id())


def _by_id(rows: Any) -> dict[str, Any]:
    return {str(r.get("id")): r for r in _rows(rows)}


def blank_parts(question: NewFillInTheBlank, old: dict[str, Any]) -> tuple[Parts, str | None]:
    """``old`` is the stored entry on update, empty on create."""
    by_name = {b.name: b for b in question.blanks}
    places = [m for m in _markers(question.question_text)[0] if m[2] in by_name]
    blanks = [by_name[name] for _, _, name in places]
    marked, had = _marked(old), stored_blanks(old) or {"blanks": []}
    ids = [*(marked[2] if marked else []), *(_new_id() for _ in blanks)][:len(blanks)]
    old_data = _dict(old.get("interaction_data"))
    old_rows = _by_id(old_data.get("blanks"))

    words = list(dict.fromkeys(b.answer for b in blanks if isinstance(b, WordBankBlank)))
    reuse = question.reuse_words if question.reuse_words is not None else bool(words and had.get("reuse_words"))
    if len(words) < sum(isinstance(b, WordBankBlank) for b in blanks) and not reuse:
        return {}, "❌ Two blanks need the same word bank word, so pass reuse_words=true. Nothing was written."
    extras = question.word_bank_extras
    if extras is None:
        taken = {_same_text(w) for w in words}
        extras = [w for w in had.get("word_bank_extras", []) if _same_text(w) not in taken] if words else []
    if words and len(words) + len(extras) < 2:
        return {}, "❌ The word bank would hold only the answer. Add word_bank_extras. Nothing was written."
    bank_ids = _Ids(_by_id(old_data.get("word_bank_choices")))

    rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    rules: dict[str, Any] = {}
    texts: list[str] = []
    for n, (blank, blank_id) in enumerate(zip(blanks, ids, strict=True)):
        children = None
        scoring: dict[str, Any]
        if isinstance(blank, TextBlank):
            rows.append({"id": blank_id, "answer_type": "openEntry"})
            text = blank.example or blank.answers[0]
            algorithm = {
                "exact": "TextInChoices", "close": "TextCloseEnough", "contains": "TextContainsAnswer", "regex": "TextRegex",
            }[blank.match]
            scoring = {"value": blank.answers if blank.match == "exact" else blank.answers[0]}
            if blank.match == "close":
                scoring |= {"ignore_case": blank.ignore_case is not False, "edit_distance": blank.typos or 1}
        elif isinstance(blank, DropdownBlank):
            choice_ids, text, algorithm = _Ids(_by_id(_dict(old_rows.get(blank_id)).get("choices"))), blank.answer, "Equivalence"
            rows.append({"id": blank_id, "answer_type": "dropdown", "choices": [
                {"id": choice_ids.get(c), "position": p, "item_body": c} for p, c in enumerate(blank.choices, start=1)]})
            scoring = {"value": choice_ids.get(blank.answer)}
            # The same dropdown may have moved; another one in its place starts fresh.
            same = [b for b in had["blanks"] if sorted(b.get("choices", [])) == sorted(blank.choices)]
            before = same[0] if same else had["blanks"][n] if len(had["blanks"]) == len(blanks) else {}
            shuffle = blank.shuffle if blank.shuffle is not None else before.get("shuffle", True)
            children = {"choices": {"shuffled": shuffle}}
        else:
            text, algorithm = blank.answer, "TextEquivalence"
            rows.append({"id": blank_id, "answer_type": "wordbank", "choices": None})
            if _dict(old_rows.get(blank_id)).get("answer_type") == "wordbank":
                children = _dict(_shuffle_rules(old).get(str(n))).get("children")
            scoring = {"value": blank.answer, "choice_id": bank_ids.get(blank.answer)}
        texts.append(text)
        rules[str(n)] = {"children": children}
        scores.append({"id": blank_id, "scoring_data": {**scoring, "blank_text": text}, "scoring_algorithm": algorithm})

    def body(render: Callable[[int], str]) -> str:
        out, cursor = [], 0
        for n, (start, end, _) in enumerate(places):
            out += [question.question_text[cursor:start], render(n)]
            cursor = end
        return "".join([*out, question.question_text[cursor:]])

    bank = sorted([*words, *extras], key=lambda w: (w.casefold(), w))  # the order must not give the answers away
    stored_bank = [str(w.get("item_body") or "") for w in _rows(old_data.get("word_bank_choices"))]
    if sorted(stored_bank) == sorted(bank):
        bank = stored_bank
    return {
        "item_body": body(lambda n: f'<span id="blank_{ids[n]}"></span>'),
        "interaction_data": {
            "blanks": rows,
            "word_bank_choices": [{"id": bank_ids.get(w), "item_body": w} for w in bank],
            "reuse_word_bank_choices": reuse,
        },
        "properties": {"shuffle_rules": {"blanks": {"children": rules}}},
        "scoring_data": {"value": scores, "working_item_body": body(lambda n: f"`{escape(texts[n], quote=False)}`")},
        "scoring_algorithm": "MultipleMethods",
    }, None


def category_parts(question: NewCategorization, old: dict[str, Any]) -> Parts:
    data = _dict(old.get("interaction_data"))
    categories, items = _Ids(_dict(data.get("categories"))), _Ids(_dict(data.get("distractors")))
    distractors = question.distractors
    if distractors is None:
        placed = {_same_text(i) for c in question.categories for i in c.items}
        distractors = [d for d in (stored_categories(old) or {}).get("distractors", []) if _same_text(d) not in placed]
    every = {items.get(i): i for i in [*(i for c in question.categories for i in c.items), *distractors]}
    return {
        "interaction_data": {
            "categories": {categories.get(c.name): {"id": categories.get(c.name), "item_body": c.name} for c in question.categories},
            # Sorted by random ID, so the order doesn't show which items belong together.
            "distractors": {i: {"id": i, "item_body": every[i]} for i in sorted(every)},
            "category_order": [categories.get(c.name) for c in question.categories],
        },
        "properties": _dict(old.get("properties")) or {"shuffle_rules": {"questions": {"shuffled": False}}},
        "scoring_data": {
            "value": [
                {
                    "id": categories.get(c.name), "scoring_data": {"value": [items.get(i) for i in c.items]},
                    "scoring_algorithm": "AllOrNothing",
                }
                for c in question.categories
            ],
            "score_method": "all_or_nothing",
        },
        "scoring_algorithm": "Categorization",
    }
