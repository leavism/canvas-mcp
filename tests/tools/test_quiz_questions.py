"""Classic quiz question tools (tools/quiz_questions.py).

``FakeCanvas`` re-implements Canvas's question parsing from the canvas-lms
source (quiz_question/answer_parsers/*.rb, question_data.rb, read 2026-12-14),
not from our own mapping: it reads only the keys the real parsers read, stores
under the names they store, merges an update over the previous question and
re-parses it, marks the first choice correct when none is, hands out new IDs
when none are sent, and strips unknown tags.
"""

import copy
import json
import re
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastmcp import Client, FastMCP
from pydantic import TypeAdapter, ValidationError

from canvas_mcp.core.quiz_question_schema import QuizQuestionInput

COURSE, QUIZ = "60366", 501
TOKEN_RE = re.compile(r"Confirmation token: (\S+)")
ADAPTER = TypeAdapter(QuizQuestionInput)
KNOWN = {"p", "b", "code", "pre", "em", "strong", "br", "span", "div", "ul", "li", "img", "iframe", "sub", "sup"}


def q(**fields: Any):
    return ADAPTER.validate_python(fields)


def sanitize(html: str) -> str:
    return re.sub(r"</?([A-Za-z][\w-]*)[^>]*>", lambda m: m.group(0) if m.group(1).lower() in KNOWN else "", html or "")


def first(answer: dict, *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in answer:
            return answer[key] if answer[key] is not None else default
    return default


THEME = ('<link rel="stylesheet" href="https://files.example/theme.css">', '<script src="https://files.example/theme.js"></script>')


def themed(record: Any, field: str = "") -> Any:
    """What Canvas returns at a school with a custom mobile theme (Api::Html::Content, seen live)."""
    if isinstance(record, dict):
        return {k: themed(v, k) for k, v in record.items()}
    if isinstance(record, list):
        return [themed(v, field) for v in record]
    if record and isinstance(record, str) and (field in ("description", "question_text", "html") or field.endswith("_html")):
        return THEME[0] + record + THEME[1]
    return copy.deepcopy(record)


class FakeCanvas:
    def __init__(self):
        self.quiz = {"id": QUIZ, "title": "Week 5", "published": False, "unpublishable": True}
        self.listed = True
        self.questions: dict[int, dict] = {}
        self.requests: list[tuple[str, str, Any]] = []
        self.next_id, self.next_answer_id = 100, 5000
        self.delete_works = True
        self.mangle: dict[str, Any] = {}

    def new_id(self) -> int:
        self.next_answer_id += 1
        return self.next_answer_id

    def parse(self, data: dict) -> dict:
        out = {k: first(data, k) for k in ("question_name", "correct_comments", "incorrect_comments", "neutral_comments")}
        out["question_name"] = out["question_name"] or "Question"
        for k in ("correct_comments_html", "incorrect_comments_html", "neutral_comments_html"):
            out[k] = sanitize(first(data, k))
        for k in ("correct_comments", "incorrect_comments", "neutral_comments"):
            assert len(out[k]) <= 5120 and len(out[k + "_html"]) <= 5120, "FieldTooLongError"
        out["question_type"] = first(data, "question_type", default="text_only_question")
        assert len(first(data, "question_text")) <= 16384, "FieldTooLongError"
        out["question_text"] = sanitize(first(data, "question_text", default="Question text"))
        out["points_possible"] = float(first(data, "points_possible") or 0)
        kind = out["question_type"].removesuffix("_question")
        answers, matches = [], []
        for a in first(data, "answers", default=[]):
            row: dict[str, Any] = {
                "id": a.get("id") or self.new_id(),
                "comments": first(a, "answer_comment", "comments"),
                "comments_html": sanitize(first(a, "answer_comment_html", "comments_html")),
            }
            weight = float(first(a, "answer_weight", "weight") or 0)
            if kind == "numerical":
                row.update(text="", weight=100, numerical_answer_type=first(a, "numerical_answer_type"))
                if row["numerical_answer_type"] == "exact_answer":
                    row.update(exact=float(first(a, "answer_exact") or 0), margin=float(first(a, "answer_error_margin") or 0))
                elif row["numerical_answer_type"] == "precision_answer":
                    row.update(approximate=float(first(a, "answer_approximate") or 0), precision=int(first(a, "answer_precision") or 0))
                else:
                    row.update(numerical_answer_type="range_answer", start=float(first(a, "answer_range_start") or 0),
                               end=float(first(a, "answer_range_end") or 0))
            elif kind == "matching":
                row.update(left=first(a, "answer_match_left"), right=first(a, "answer_match_right"),
                           text=first(a, "answer_match_left"))
                same = next((m for m in matches if m["text"] == row["right"]), None)
                row["match_id"] = same["match_id"] if same else (a.get("match_id") or self.new_id())
                if a.get("answer_match_left_html"):
                    row["left_html"] = row["html"] = sanitize(a["answer_match_left_html"])
                if not same:
                    matches.append({"text": row["right"], "match_id": row["match_id"]})
            else:
                row.update(text=first(a, "answer_text", "text"), weight=weight)
                if kind in ("multiple_choice", "multiple_answers"):
                    row["html"] = sanitize(first(a, "answer_html", "html") if kind == "multiple_choice" else first(a, "answer_html"))
                if kind == "short_answer":
                    row["weight"] = 100
                if kind in ("fill_in_multiple_blanks", "multiple_dropdowns"):
                    row["blank_id"] = first(a, "blank_id")
                if kind == "multiple_dropdowns":
                    row["weight"] = float(a.get("answer_weight") or 0)  # never reads the stored "weight"
            answers.append(row)
        if kind in ("multiple_choice", "multiple_answers") and answers and not any(a["weight"] == 100 for a in answers):
            answers[0]["weight"] = 100.0
        if kind == "multiple_dropdowns":
            for blank in {a["blank_id"] for a in answers}:
                group = [a for a in answers if a["blank_id"] == blank]
                if not any(a["weight"] == 100 for a in group):
                    group[0]["weight"] = 100
        if kind == "matching":
            out["matching_answer_incorrect_matches"] = first(data, "matching_answer_incorrect_matches")
            for text in out["matching_answer_incorrect_matches"].split("\n"):
                if text and text not in [m["text"] for m in matches]:
                    matches.append({"text": text, "match_id": self.new_id()})
            out["matches"] = matches
        out["answers"] = answers
        return out

    def store(self, question_id: int, data: dict) -> dict:
        previous = self.questions.get(question_id, {})
        merged = {**previous, **{k: v for k, v in data.items() if v is not None}}
        record = {**self.parse(merged), "id": question_id, "quiz_id": QUIZ, "position": None, "quiz_group_id": None}
        record.update(self.mangle)
        self.questions[question_id] = record
        return themed(record)

    def writes(self) -> list[tuple[str, str, Any]]:
        return [r for r in self.requests if r[0] != "get"]

    async def request(self, method: str, endpoint: str, params=None, data=None, **kwargs):
        self.requests.append((method, endpoint, copy.deepcopy(data)))
        base = f"/courses/{COURSE}/quizzes/{QUIZ}"
        if endpoint == base and method == "get":
            return copy.deepcopy(self.quiz)
        if endpoint == f"{base}/questions" and method == "post":
            self.next_id += 1
            return self.store(self.next_id, json.loads(json.dumps(data))["question"])
        match = re.fullmatch(rf"{base}/questions/(\d+)", endpoint)
        if not match or int(match.group(1)) not in self.questions:
            return {"error": "HTTP error: 404, Details: not found"}
        question_id = int(match.group(1))
        if method == "put":
            return self.store(question_id, json.loads(json.dumps(data))["question"])
        if method == "delete":
            if self.delete_works:
                del self.questions[question_id]
            return {}
        return themed(self.questions[question_id])

    async def paginate(self, endpoint: str, params=None, **kwargs):
        self.requests.append(("get", endpoint, None))
        if endpoint.endswith("/questions"):
            return themed(list(self.questions.values()))
        return [copy.deepcopy(self.quiz)] if self.listed else []


@pytest.fixture
def canvas():
    return FakeCanvas()


@pytest.fixture
def server(canvas):
    from canvas_mcp.tools import quiz_questions, quizzes

    async def resolve(course):
        return (COURSE, None) if str(course) == COURSE else (None, "Could not find course")

    async def code(course_id):
        return "CS 101"

    with patch.object(quizzes, "resolve_numeric_course_id", side_effect=resolve), \
         patch.object(quizzes, "get_course_code", side_effect=code), \
         patch.object(quizzes, "make_canvas_request", side_effect=canvas.request), \
         patch.object(quizzes, "fetch_all_paginated_results", side_effect=canvas.paginate), \
         patch.object(quiz_questions, "make_canvas_request", side_effect=canvas.request), \
         patch.object(quiz_questions, "fetch_all_paginated_results", side_effect=canvas.paginate):
        quiz_questions._UPDATE_QUESTION_GUARD.reset()
        quiz_questions._DELETE_QUESTION_GUARD.reset()
        mcp = FastMCP("test")
        quizzes.register_educator_quiz_tools(mcp)
        quiz_questions.register_educator_quiz_question_tools(mcp)
        yield mcp


@pytest.fixture
def call(server):
    """Call a tool through a real MCP client, so wire schemas are exercised too."""
    async def run(name: str, **arguments: Any) -> str:
        async with Client(server) as client:
            result = await client.call_tool(
                name, {"course_identifier": COURSE, "quiz_id": QUIZ, **arguments}, raise_on_error=False)
            return ("TOOL ERROR " if result.is_error else "") + result.content[0].text
    return run


MC = {"question_type": "multiple_choice", "question_text": "<p>Pick one</p>", "points": 2,
      "answers": [{"text": "A", "correct": False, "feedback": "<b>no</b>"}, {"text": "List<String>", "correct": True},
                  {"html": "<code>x</code>", "correct": False}]}
VALID = {
    "multiple_choice": MC,
    "true_false": {"question_type": "true_false", "question_text": "Java is typed", "points": 1, "correct_answer": True},
    "multiple_answers": {"question_type": "multiple_answers", "question_text": "Pick some", "points": 1,
                         "answers": [{"text": "A", "correct": True}, {"text": "B", "correct": True}, {"text": "C", "correct": False}]},
    "short_answer": {"question_type": "short_answer", "question_text": "Capital?", "points": 1,
                     "answers": [{"text": "Sacramento"}, {"text": "sacramento, CA"}]},
    "fill_in_multiple_blanks": {"question_type": "fill_in_multiple_blanks", "question_text": "[a] and [b]", "points": 2,
                                "answers": [{"blank_id": "a", "text": "x"}, {"blank_id": "a", "text": "X"}, {"blank_id": "b", "text": "y"}]},
    "multiple_dropdowns": {"question_type": "multiple_dropdowns", "question_text": "[c] or [d]", "points": 2,
                           "answers": [{"blank_id": "c", "text": "1", "correct": False}, {"blank_id": "c", "text": "2", "correct": True},
                                       {"blank_id": "d", "text": "1", "correct": False}, {"blank_id": "d", "text": "3", "correct": True}]},
    "matching": {"question_type": "matching", "question_text": "Match", "points": 3, "distractors": ["Lion", "Bear"],
                 "pairs": [{"left": "dog", "right": "bark"}, {"left": "cat", "right": "meow"}, {"left": "kitten", "right": "meow"}]},
    "numerical": {"question_type": "numerical", "question_text": "Pi?", "points": 1,
                  "answers": [{"kind": "exact", "value": 3.14, "margin": 0.01}, {"kind": "range", "start": 3.1, "end": 3.2},
                              {"kind": "precision", "value": 3.14159, "digits": 3}]},
    "essay": {"question_type": "essay", "question_text": "Explain", "points": 10},
    "file_upload": {"question_type": "file_upload", "question_text": "Upload", "points": 10},
    "text_only": {"question_type": "text_only", "question_text": "Read this first"},
}


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("kind", sorted(VALID))
async def test_every_type_is_created_and_verified(call, canvas, kind):
    result = await call("create_quiz_question", question=VALID[kind])
    assert "✅" in result and "Verified" in result, result
    assert len(canvas.writes()) == 1
    stored = canvas.questions[101]
    assert stored["question_type"] == f"{kind}_question"


@pytest.mark.asyncio
async def test_canvas_stores_the_right_answers(call, canvas):
    for kind in ("multiple_choice", "true_false", "multiple_dropdowns", "matching", "numerical", "fill_in_multiple_blanks"):
        assert "✅" in await call("create_quiz_question", question=VALID[kind])
    mc, tf, dd, match, num, fib = (canvas.questions[i] for i in range(101, 107))
    assert [(a["text"], a["html"], a["weight"]) for a in mc["answers"]] == [
        ("A", "", 0), ("List<String>", "", 100), ("", "<code>x</code>", 0)]
    assert mc["answers"][0]["comments_html"] == "<b>no</b>"
    assert [(a["text"], a["weight"]) for a in tf["answers"]] == [("True", 100), ("False", 0)]
    assert [(a["blank_id"], a["text"]) for a in dd["answers"] if a["weight"] == 100] == [("c", "2"), ("d", "3")]
    assert [(a["left"], a["right"]) for a in match["answers"]] == [("dog", "bark"), ("cat", "meow"), ("kitten", "meow")]
    assert sorted(m["text"] for m in match["matches"]) == ["Bear", "Lion", "bark", "meow"]
    assert (num["answers"][0]["exact"], num["answers"][0]["margin"]) == (3.14, 0.01)
    assert (num["answers"][1]["start"], num["answers"][1]["end"]) == (3.1, 3.2)
    assert (num["answers"][2]["approximate"], num["answers"][2]["precision"]) == (3.14159, 3)
    assert {a["weight"] for a in fib["answers"]} == {100}


@pytest.mark.parametrize("changes, needle", [
    ({"answers": [{"text": "A", "correct": False}, {"text": "B", "correct": False}]}, "exactly one correct"),
    ({"answers": [{"text": "A", "correct": True}, {"text": "B", "correct": True}]}, "exactly one correct"),
    ({"answers": [{"text": "A", "correct": True}]}, "at least 2"),
    ({"answers": [{"text": "A", "correct": True}, {"text": "A", "correct": False}]}, "different"),
    ({"answers": [{"text": "A", "html": "<b>A</b>", "correct": True}, {"text": "B", "correct": False}]}, "not both"),
    ({"answers": [{"text": "A"}, {"text": "B", "correct": True}]}, "correct"),
    ({"answers": [{"text": "A", "correct": True, "answer_weight": 50}, {"text": "B", "correct": False}]}, "Extra inputs"),
    ({"published": True}, "Extra inputs"),
    ({"points": -1}, "greater than or equal"),
    ({"points": float("nan")}, "finite"),
    ({"question_text": "x" * 16385}, "at most 16384"),
    ({"correct_feedback": "x" * 5121}, "at most 5120"),
    ({"question_type": "calculated"}, "does not match any"),
])
def test_bad_multiple_choice_is_rejected(changes, needle):
    with pytest.raises(ValidationError, match=re.escape(needle)):
        q(**{**MC, **changes})


@pytest.mark.parametrize("kind, changes, needle", [
    ("multiple_answers", {"answers": [{"text": "A", "correct": False}, {"text": "B", "correct": False}]}, "at least one correct"),
    ("fill_in_multiple_blanks", {"answers": [{"blank_id": "zz", "text": "x"}]}, "no [zz]"),
    ("fill_in_multiple_blanks", {"answers": [{"blank_id": "a.*", "text": "x"}]}, "pattern"),
    ("multiple_dropdowns", {"answers": [{"blank_id": "c", "text": "1", "correct": False}, {"blank_id": "c", "text": "2", "correct": False}]}, "[c] needs exactly one"),
    ("matching", {"distractors": ["meow"]}, "cannot equal"),
    ("matching", {"distractors": ["a\nb"]}, "line break"),
    ("numerical", {"answers": [{"kind": "range", "start": 5, "end": 1}]}, "start must not"),
    ("numerical", {"answers": [{"kind": "exact", "value": float("inf")}]}, "finite"),
    ("text_only", {"points": 5}, "Extra inputs"),
    ("essay", {"answers": []}, "Extra inputs"),
])
def test_bad_questions_of_other_types_are_rejected(kind, changes, needle):
    with pytest.raises(ValidationError, match=re.escape(needle)):
        q(**{**VALID[kind], **changes})


@pytest.mark.asyncio
async def test_invalid_question_never_reaches_canvas(call, canvas):
    result = await call("create_quiz_question", question={**MC, "answers": []})
    assert result.startswith("TOOL ERROR") and canvas.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"question_text": "<p>What does List<String> hold?</p>"},
    {"correct_feedback": "use #include <vector>"},
    {"question_text": "Pick <script>alert(1)</script>"},
    {"answers": [{"html": "Map<K, V>", "correct": True}, {"text": "B", "correct": False}]},
])
async def test_tags_canvas_would_drop_are_refused(call, canvas, changes):
    result = await call("create_quiz_question", question={**MC, **changes})
    assert "Canvas would remove" in result and canvas.requests == []


@pytest.mark.asyncio
async def test_escaped_code_and_comparisons_are_accepted(call, canvas):
    text = "<p>For List&lt;String&gt; when i &lt; 3 and arr[0] > 1?</p>"
    assert "✅" in await call("create_quiz_question", question={**MC, "question_text": text})


@pytest.mark.asyncio
async def test_fence_markers_are_refused(call, canvas):
    from canvas_mcp.core.untrusted_content import fence_untrusted_inline

    pasted = fence_untrusted_inline("A", "quiz answer")
    result = await call("create_quiz_question", question={
        **MC, "answers": [{"text": pasted, "correct": True}, {"text": "B", "correct": False}]})
    assert "✅" not in result and canvas.requests == []


@pytest.mark.asyncio
async def test_duplicate_question_refused_unless_allowed(call, canvas):
    await call("create_quiz_question", question=MC)
    again = await call("create_quiz_question", question=MC)
    assert "already has this question" in again and "101" in again and len(canvas.writes()) == 1
    assert "✅" in await call("create_quiz_question", question=MC, allow_duplicate=True)


@pytest.mark.asyncio
async def test_create_refuses_answer_ids_and_deleted_quizzes(call, canvas):
    with_id = {**MC, "answers": [{"text": "A", "correct": True, "id": 5}, {"text": "B", "correct": False}]}
    assert "only for updating" in await call("create_quiz_question", question=with_id)
    canvas.listed = False
    assert "has been deleted" in await call("create_quiz_question", question=MC)
    assert canvas.writes() == []


@pytest.mark.asyncio
async def test_create_reports_what_canvas_stored_differently(call, canvas):
    canvas.mangle = {"points_possible": 0.0}
    result = await call("create_quiz_question", question=MC)
    assert "Could not confirm" in result and "points" in result and "✅" not in result


@pytest.mark.asyncio
async def test_published_quiz_warns_to_save(call, canvas):
    assert "click Save" not in await call("create_quiz_question", question=VALID["essay"])
    canvas.quiz["published"] = True
    assert "click Save" in await call("create_quiz_question", question=VALID["true_false"])


@pytest.mark.asyncio
async def test_unanswered_brackets_are_noted(call):
    question = {**VALID["fill_in_multiple_blanks"], "question_text": "arr[0] is [a] and [b]"}
    result = await call("create_quiz_question", question=question)
    assert "✅" in result and "[0] in the text has no answer" in result


# ---------------------------------------------------------------------------
# update
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("kind", sorted(VALID))
async def test_changing_only_the_text_keeps_every_answer_and_id(call, canvas, kind):
    await call("create_quiz_question", question=VALID[kind])
    before = copy.deepcopy(canvas.questions[101])
    result = await call("update_quiz_question", question_id=101,
                        question={**VALID[kind], "question_text": VALID[kind]["question_text"] + " please"})
    assert "✅" in result and "Changed: question_text\n" in result, result
    after = canvas.questions[101]
    assert after["answers"] == before["answers"]
    if kind == "matching":
        real = {"bark", "meow"}
        assert [m for m in after["matches"] if m["text"] in real] == [m for m in before["matches"] if m["text"] in real]


@pytest.mark.asyncio
async def test_omitted_name_and_feedback_are_kept_and_empty_clears(call, canvas):
    await call("create_quiz_question", question={**MC, "name": "Q1", "correct_feedback": "<b>Yes</b>"})
    bare = {**MC, "points": 3, "answers": [{"text": "A", "correct": False}, *MC["answers"][1:]]}
    await call("update_quiz_question", question_id=101, question=bare)
    stored = canvas.questions[101]
    assert (stored["question_name"], stored["correct_comments_html"], stored["points_possible"]) == ("Q1", "<b>Yes</b>", 3)
    assert stored["answers"][0]["comments_html"] == "<b>no</b>"
    await call("update_quiz_question", question_id=101, question={**bare, "correct_feedback": ""})
    assert canvas.questions[101]["correct_comments_html"] == ""


@pytest.mark.asyncio
async def test_reworded_answer_keeps_its_id_when_named(call, canvas):
    await call("create_quiz_question", question=MC)
    ids = [a["id"] for a in canvas.questions[101]["answers"]]
    answers = [{"text": "Alpha", "correct": False, "id": ids[0]}, *MC["answers"][1:]]
    assert "✅" in await call("update_quiz_question", question_id=101, question={**MC, "answers": answers})
    assert [a["id"] for a in canvas.questions[101]["answers"]] == ids

    answers[0]["id"] = 999999
    assert "no answer with ID" in await call("update_quiz_question", question_id=101, question={**MC, "answers": answers})


@pytest.mark.asyncio
async def test_update_refuses_type_change_and_drift(call, canvas):
    await call("create_quiz_question", question=MC)
    assert "type can't be changed" in await call("update_quiz_question", question_id=101, question=VALID["essay"])
    shown = await call("get_quiz_question", question_id=101)
    sha = re.search(r"question_sha256: ([0-9a-f]{64})", shown).group(1)
    canvas.questions[101]["points_possible"] = 9.0
    assert "changed since" in await call("update_quiz_question", question_id=101, question=MC, expect_question_sha256=sha)
    assert len(canvas.writes()) == 1


FLIPPED = {**MC, "answers": [{"text": "A", "correct": True}, {"text": "List<String>", "correct": False}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("unpublishable", [False, None])
async def test_after_submissions_update_needs_regrade_choice_and_token(call, canvas, unpublishable):
    await call("create_quiz_question", question=MC)
    canvas.quiz.update(published=True, unpublishable=unpublishable)
    first_id, second_id, third_id = (a["id"] for a in canvas.questions[101]["answers"])

    assert "pass regrade_option" in await call("update_quiz_question", question_id=101, question=FLIPPED)
    args = {"question_id": 101, "question": FLIPPED, "regrade_option": "current_and_previous_correct"}
    preview = await call("update_quiz_question", **args)
    assert f"Answer {first_id} becomes correct" in preview and f"Answer {second_id} becomes incorrect" in preview
    assert f"Answer {third_id} is removed" in preview and "scores change" in preview
    assert len(canvas.writes()) == 1
    token = TOKEN_RE.search(preview).group(1)

    other = await call("update_quiz_question", **{**args, "regrade_option": "full_credit"}, confirmation_token=token)
    assert "❌" in other and len(canvas.writes()) == 1

    token = TOKEN_RE.search(await call("update_quiz_question", **args)).group(1)
    done = await call("update_quiz_question", **args, confirmation_token=token)
    assert "✅" in done and "is queued" in done and "click Save" in done
    assert canvas.writes()[-1][2]["question"]["regrade_option"] == "current_and_previous_correct"


@pytest.mark.asyncio
async def test_types_canvas_cannot_regrade_send_no_option(call, canvas):
    await call("create_quiz_question", question=VALID["essay"])
    canvas.quiz.update(published=True, unpublishable=False)
    args = {"question_id": 101, "question": {**VALID["essay"], "points": 5}}
    assert "can't regrade essay" in await call("update_quiz_question", **args, regrade_option="full_credit")
    token = TOKEN_RE.search(await call("update_quiz_question", **args, regrade_option="no_regrade")).group(1)
    assert "✅" in await call("update_quiz_question", **args, regrade_option="no_regrade", confirmation_token=token)
    assert "regrade_option" not in canvas.writes()[-1][2]["question"]


# ---------------------------------------------------------------------------
# delete, reads, transport
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_delete_is_two_step_and_verified(call, canvas):
    await call("create_quiz_question", question=MC)
    preview = await call("delete_quiz_question_with_confirmation", question_id=101)
    assert "PREVIEW" in preview and "Pick one" in preview and len(canvas.writes()) == 1
    token = TOKEN_RE.search(preview).group(1)
    done = await call("delete_quiz_question_with_confirmation", question_id=101, confirmation_token=token)
    assert "✅" in done and "0 question(s) left" in done and canvas.questions == {}


@pytest.mark.asyncio
async def test_delete_token_dies_on_change_and_failed_delete_is_not_success(call, canvas):
    await call("create_quiz_question", question=MC)
    token = TOKEN_RE.search(await call("delete_quiz_question_with_confirmation", question_id=101)).group(1)
    canvas.questions[101]["points_possible"] = 9.0
    assert "❌" in await call("delete_quiz_question_with_confirmation", question_id=101, confirmation_token=token)
    assert len(canvas.writes()) == 1
    canvas.delete_works = False
    token = TOKEN_RE.search(await call("delete_quiz_question_with_confirmation", question_id=101)).group(1)
    result = await call("delete_quiz_question_with_confirmation", question_id=101, confirmation_token=token)
    assert "Could not confirm" in result and "✅" not in result


@pytest.mark.asyncio
async def test_empty_204_reply_is_success_not_an_error():
    from canvas_mcp.core import client as client_module

    transport = httpx.MockTransport(lambda request: httpx.Response(204))
    async with httpx.AsyncClient(transport=transport) as http:
        with patch.object(client_module, "_get_http_client", return_value=http), \
             patch.dict("os.environ", {"CANVAS_API_TOKEN": "t", "CANVAS_API_URL": "https://canvas.example/api/v1"}):
            assert await client_module.make_canvas_request("delete", "/courses/1/quizzes/2/questions/3") == {}


# ---------------------------------------------------------------------------
# Code that looks like real HTML, and answers told apart only by an image
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("html", [
    "<p>What does if (a<b && c>d) print?</p>",
    "<p>A List<I> value</p>",
    "<p>Map<P, V> m</p>",
    "<p>List<P> items</p>",
    "<p>if (a<b) return;</p>",
    "<p>cout<<a<<b>>c</p>",
    "<p>i < 3</p>",
    "<p>a <b and c> d</p>",
    "<p>Comment: <!-- hidden --> shown</p>",
    "<!DOCTYPE html><p>x</p>",
    "<p><?php echo 1 ?></p>",
    "<p>vector<a> v</p>",
    "<p>x<s>gone</s></p>",
    "<p>one<p>two",
    "<p>What does Set<Area> hold?</p>",
    "<p>List<Track> or List<Img></p>",
    "<p>Which element does </strong> close?</p>",
    "<pre>/// <summary>Prints.</summary></pre>",
    '<pre>/// <param name="name">Who</param></pre>',
    "<p>Run <code>cp <source> /tmp/</code></p>",
    '<audio src="https://e.com/a.mp3" controls /><p>Which word?</p>',
    '<iframe srcdoc="&lt;p&gt;x&lt;/p&gt;" width="5"></iframe>',
])
def test_code_canvas_would_swallow_is_refused(html):
    from canvas_mcp.core.quiz_question_schema import unescaped_code_error

    assert unescaped_code_error(q(**{**MC, "question_text": html})) is not None


@pytest.mark.parametrize("html", [
    "<p>H<sub>2</sub>O and x<sup>2</sup><br>next<br/></p>",
    "<p>if (a &lt; b &amp;&amp; c &gt; d) and a > 3</p>",
    "<ul><li>a</li><li>b</li></ul>",
    '<p><img src="/courses/1/files/5/preview" alt="if a < b > c" width=20> text</p>',
    '<iframe src="https://example.com/v" allowfullscreen></iframe>',
    '<pre><code class="java">List&lt;String&gt; x;</code></pre>',
    '<math><mi>x</mi><mo>&lt;</mo><mn>3</mn><mspace width="1em"/></math>',
    '<table><tbody><tr><td style="color: red">1</td></tr></tbody></table>',
    "plain text",
    '<video controls><source src="/a.mp4" type="video/mp4"></source><track src="/a.vtt"></video>',
    "<table><colgroup><col><col></colgroup><tr><td>1</td></tr></table>",
    "<details><summary>Hint</summary>Think</details>",
    '<object data="/x"><param name="a" value="b"></object>',
    '<embed src="/x.pdf"></embed>',
])
def test_real_html_is_accepted(html):
    from canvas_mcp.core.quiz_question_schema import unescaped_code_error

    assert unescaped_code_error(q(**{**MC, "question_text": html})) is None


def _images(*specs):
    return {**MC, "answers": [{"html": f'<img src="{src}">', "correct": ok, **extra} for src, ok, extra in specs]}


@pytest.mark.asyncio
async def test_reordered_image_answers_keep_their_own_ids(call, canvas):
    await call("create_quiz_question", question=_images(("a.png", True, {}), ("b.png", False, {})))
    ids = {re.search(r'src="(.*?)"', a["html"]).group(1): a["id"] for a in canvas.questions[101]["answers"]}
    result = await call("update_quiz_question", question_id=101,
                        question=_images(("b.png", False, {}), ("a.png", True, {})))
    assert "✅" in result
    after = {re.search(r'src="(.*?)"', a["html"]).group(1): a["id"] for a in canvas.questions[101]["answers"]}
    assert after == ids


@pytest.mark.asyncio
async def test_look_alike_answers_need_explicit_ids(call, canvas):
    styled = {**MC, "answers": [{"html": "<b>x</b>", "correct": True}, {"html": "<i>x</i>", "correct": False}]}
    assert "✅" in await call("create_quiz_question", question=styled)
    first_id, second_id = (a["id"] for a in canvas.questions[101]["answers"])
    refused = await call("update_quiz_question", question_id=101, question={**styled, "points": 3})
    assert "look the same" in refused and len(canvas.writes()) == 1
    with_ids = {**styled, "points": 3, "answers": [
        {"html": "<i>x</i>", "correct": False, "id": second_id}, {"html": "<b>x</b>", "correct": True, "id": first_id}]}
    assert "✅" in await call("update_quiz_question", question_id=101, question=with_ids)
    assert [a["id"] for a in canvas.questions[101]["answers"]] == [second_id, first_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored, confirmed", [
    ('<p>See <img src="https://canvas.example/courses/1/files/5/preview?verifier=abc" loading="lazy"> '
     '<a href="https://ex.com/a?x=1&amp;y=2" target="_blank">here</a></p>', True),
    ('<p>See <img> <a href="https://ex.com/a?x=1&amp;y=2">here</a></p>', False),
    ('<p>See <img src="/courses/1/files/5/preview"> <a>here</a></p>', False),
    ('<p>See <img src="/courses/1/files/6/preview"> <a href="https://ex.com/a?x=1&amp;y=2">here</a></p>', False),
])
async def test_lost_images_and_links_are_not_called_verified(call, canvas, stored, confirmed):
    canvas.mangle = {"question_text": stored}
    text = '<p>See <img src="/courses/1/files/5/preview"> <a href="https://ex.com/a?x=1&amp;y=2">here</a></p>'
    result = await call("create_quiz_question", question={**MC, "question_text": text})
    assert ("✅" in result) is confirmed
    assert ("Could not confirm" in result) is not confirmed


@pytest.mark.asyncio
async def test_two_image_only_questions_are_not_duplicates(call, canvas):
    for name in ("a.png", "b.png"):
        assert "✅" in await call("create_quiz_question", question={**MC, "question_text": f'<img src="{name}">'})


@pytest.mark.asyncio
async def test_rejections_give_the_reason_and_timeouts_say_maybe_saved(call, canvas):
    from canvas_mcp.core.write_outcome import RequestFailure, WriteOutcome

    original = canvas.request

    def failing(error):
        async def request(method, endpoint, **kwargs):
            return error if method == "post" else await original(method, endpoint, **kwargs)
        return request

    from canvas_mcp.tools import quiz_questions as mod

    rejected = RequestFailure("HTTP error: 422, Details: {'errors': 'points too high'}", WriteOutcome.REJECTED)
    with patch.object(mod, "make_canvas_request", side_effect=failing(rejected)):
        result = await call("create_quiz_question", question=MC)
    assert result.startswith("Error creating question: HTTP error: 422") and "points too high" in result
    assert "UNTRUSTED CANVAS CONTENT" in result

    timeout = RequestFailure("Request failed: timed out", WriteOutcome.MAY_HAVE_WRITTEN)
    with patch.object(mod, "make_canvas_request", side_effect=failing(timeout)):
        result = await call("create_quiz_question", question=MC)
    assert "may have been saved" in result and "Error creating" not in result


# ---------------------------------------------------------------------------
# Reading a question and sending it back must not change it
# ---------------------------------------------------------------------------

def _unfence(text: str) -> str:
    """The value a careful reader takes out of either fence form."""
    block = re.match(r"\s*<<<UNTRUSTED CANVAS CONTENT[^\n]*\n(.*?)\n<<<END UNTRUSTED CANVAS CONTENT>>>", text, re.DOTALL)
    return block.group(1) if block else re.match(r"\s*<<<[^:]*: (.*)>>>", text).group(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["x >>> 2", ">>> print(x)", "List<String>", "a >> b", "for i:\n    go()", "a >>>> b"])
async def test_answers_survive_being_read_and_sent_back(call, canvas, answer):
    question = {**MC, "answers": [{"text": answer, "correct": True}, {"text": "other", "correct": False}]}
    await call("create_quiz_question", question=question)
    before = copy.deepcopy(canvas.questions[101]["answers"])
    shown = await call("get_quiz_question", question_id=101)
    read = _unfence(shown.split("Text:", 1)[1])
    assert read == answer
    question["answers"][0]["text"] = read
    assert "✅" in await call("update_quiz_question", question_id=101, question={**question, "points": 5})
    assert canvas.questions[101]["answers"] == before


@pytest.mark.asyncio
async def test_changed_code_indentation_is_reported_and_previewed(call, canvas):
    code = "<pre>for i in x:\n    a()\n{}b()</pre>"
    await call("create_quiz_question", question={**MC, "question_text": code.format("    ")})
    canvas.quiz.update(published=True, unpublishable=False)
    args = {"question_id": 101, "question": {**MC, "question_text": code.format("")}, "regrade_option": "no_regrade"}
    preview = await call("update_quiz_question", **args)
    assert "Changes: question_text (formatting or spacing only)" in preview
    done = await call("update_quiz_question", **args, confirmation_token=TOKEN_RE.search(preview).group(1))
    assert "Changed: question_text (formatting or spacing only)" in done


@pytest.mark.asyncio
async def test_no_regrade_cancels_an_earlier_choice(call, canvas):
    """Canvas keeps one regrade row per question; only sending an option replaces it."""
    await call("create_quiz_question", question=MC)
    canvas.quiz.update(published=True, unpublishable=False)
    sent = []
    for option, expected in (("full_credit", "before changing any setting"), ("no_regrade", "cancels")):
        args = {"question_id": 101, "question": FLIPPED, "regrade_option": option}
        preview = await call("update_quiz_question", **args)
        done = await call("update_quiz_question", **args, confirmation_token=TOKEN_RE.search(preview).group(1))
        assert expected in preview + done
        assert ("is queued" in done) is (option != "no_regrade")
        sent.append(canvas.writes()[-1][2]["question"].get("regrade_option"))
    assert sent == ["full_credit", "no_regrade"]


@pytest.mark.asyncio
async def test_links_canvas_tidies_are_still_verified(call, canvas):
    for number, (sent, stored) in enumerate((
        ("https://ex.com/map?zoom=3&region=us&section=2", "https://ex.com/map?zoom=3&amp;region=us&amp;section=2"),
        ("/calendar", "https://canvas.example/calendar"),
        ("/courses/1/", "https://canvas.example/courses/1"),
        ("http://[your-ip]/", "http://[your-ip]/"),
    )):
        canvas.mangle = {"question_text": f'<p>{number} <a href="{stored}">x</a></p>'}
        with patch("canvas_mcp.core.quiz_question_schema._canvas_host", return_value="canvas.example"):
            result = await call("create_quiz_question", question={**MC, "question_text": f'<p>{number} <a href="{sent}">x</a></p>'})
        assert "✅" in result, (sent, result)


@pytest.mark.asyncio
async def test_answers_that_show_nothing_are_refused(call, canvas):
    blank = {**MC, "answers": [{"html": "<br>", "correct": True}, {"html": "<hr>", "correct": False}]}
    assert "shows nothing" in await call("create_quiz_question", question=blank)
    assert "shows nothing" in await call("create_quiz_question", question={**MC, "question_text": '<a href="/x"></a>'})
    assert canvas.writes() == []
    clip = '<p><iframe src="/media_attachments_iframe/55?type=audio" title="Clip"></iframe></p>'
    assert "✅" in await call("create_quiz_question", question={**MC, "question_text": clip})


@pytest.mark.asyncio
async def test_rewording_a_pair_does_not_drop_its_picture(call, canvas):
    await call("create_quiz_question", question=VALID["matching"])
    pair = canvas.questions[101]["answers"][0]
    pair["left_html"] = pair["html"] = '<p>dog <img src="/courses/1/files/5/preview"></p>'
    reworded = {**VALID["matching"], "pairs": [{"left": "a dog", "right": "bark", "id": pair["id"]}, *VALID["matching"]["pairs"][1:]]}
    assert "would delete" in await call("update_quiz_question", question_id=101, question=reworded)
    assert "✅" in await call("update_quiz_question", question_id=101, question={**VALID["matching"], "points": 4})
    assert "img" in canvas.questions[101]["answers"][0]["left_html"]


@pytest.mark.asyncio
async def test_blank_names_with_dots_work(call):
    question = {**VALID["fill_in_multiple_blanks"], "question_text": "[q1.a] x", "answers": [{"blank_id": "q1.a", "text": "y"}]}
    assert "✅" in await call("create_quiz_question", question=question)


@pytest.mark.asyncio
async def test_timed_out_update_and_delete_say_maybe(call, canvas):
    from canvas_mcp.core.write_outcome import RequestFailure, WriteOutcome
    from canvas_mcp.tools import quiz_questions as mod

    await call("create_quiz_question", question=MC)
    token = TOKEN_RE.search(await call("delete_quiz_question_with_confirmation", question_id=101)).group(1)
    original = canvas.request

    async def timing_out(method, endpoint, **kwargs):
        if method in ("put", "delete"):
            return RequestFailure("Request failed: ", WriteOutcome.MAY_HAVE_WRITTEN)
        return await original(method, endpoint, **kwargs)

    with patch.object(mod, "make_canvas_request", side_effect=timing_out):
        updated = await call("update_quiz_question", question_id=101, question={**MC, "points": 9})
        deleted = await call("delete_quiz_question_with_confirmation", question_id=101, confirmation_token=token)
    assert "may have been saved" in updated and "may have been deleted" in deleted


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", sorted(VALID))
async def test_school_theme_files_are_neither_shown_nor_sent_back(call, canvas, kind):
    await call("create_quiz_question", question=VALID[kind])
    shown = await call("get_quiz_question", question_id=101)
    assert "theme.css" not in shown and "theme.js" not in shown
    text = _unfence(shown.split("Question text (HTML):", 1)[1])
    sha = re.search(r"question_sha256: ([0-9a-f]{64})", shown).group(1)
    result = await call("update_quiz_question", question_id=101, question={**VALID[kind], "question_text": text},
                        expect_question_sha256=sha)
    assert "Changed: nothing (already as requested)" in result, result
    assert "theme." not in json.dumps(canvas.writes())


def test_plain_text_answers_about_link_tags_are_kept():
    from canvas_mcp.core.quiz_question_schema import without_theme_files

    tag = '<link rel="stylesheet" href="a.css">'
    record = {"question_text": THEME[0] * 2 + "<p>x</p>" + THEME[1] * 2, "answers": [{"text": tag, "html": ""}]}
    assert without_theme_files(record) == {"question_text": "<p>x</p>", "answers": [{"text": tag, "html": ""}]}


@pytest.mark.asyncio
async def test_options_of_a_copied_matching_question_are_shown_and_kept(call, canvas):
    """Course copy leaves distractors only in ``matches`` (qti_exporter associate_interaction.rb)."""
    await call("create_quiz_question", question={**VALID["matching"], "distractors": ["x >>> 2", "Bear"]})
    canvas.questions[101]["matching_answer_incorrect_matches"] = None
    assert sorted(_unfence((await call("get_quiz_question", question_id=101)).split("matches:", 1)[1]).split("\n")) == ["Bear", "x >>> 2"]
    without = {k: v for k, v in VALID["matching"].items() if k != "distractors"}
    refused = await call("update_quiz_question", question_id=101, question={**without, "points": 4})
    assert "2 extra wrong option(s)" in refused and len(canvas.writes()) == 1
    kept = await call("update_quiz_question", question_id=101, question={**without, "points": 4, "distractors": ["x >>> 2", "Bear"]})
    assert "Changed: points\n" in kept
    gone = await call("update_quiz_question", question_id=101, question={**without, "points": 4, "distractors": []})
    assert "Changed: distractors\n" in gone


@pytest.mark.asyncio
async def test_correcting_one_side_of_a_formatted_pair_keeps_the_other(call, canvas):
    await call("create_quiz_question", question=VALID["matching"])
    pair = canvas.questions[101]["answers"][0]
    pair["left_html"] = pair["html"] = "<p>d<sub>o</sub>g</p>"
    canvas.quiz.update(published=True, unpublishable=False)
    same = {"question_id": 101, "question": {**VALID["matching"], "points": 4}, "regrade_option": "no_regrade"}
    assert "Changes: points\n" in await call("update_quiz_question", **same)
    canvas.quiz.update(published=False, unpublishable=True)
    fixed = {**VALID["matching"], "pairs": [{"left": "dog", "right": "woof"}, *VALID["matching"]["pairs"][1:]]}
    assert "✅" in await call("update_quiz_question", question_id=101, question=fixed)
    stored = canvas.questions[101]["answers"][0]
    assert (stored["id"], stored["right"], stored["left_html"]) == (pair["id"], "woof", "<p>d<sub>o</sub>g</p>")


@pytest.mark.asyncio
async def test_a_picture_pair_can_be_removed_on_purpose(call, canvas):
    await call("create_quiz_question", question=VALID["matching"])
    pair = canvas.questions[101]["answers"][0]
    pair["left_html"] = pair["html"] = '<p><img src="/courses/1/files/5/preview"></p>'
    fewer = {**VALID["matching"], "pairs": VALID["matching"]["pairs"][1:]}
    assert "✅" in await call("update_quiz_question", question_id=101, question=fewer)
    assert len(canvas.questions[101]["answers"]) == 2


@pytest.mark.asyncio
async def test_a_typo_fix_with_no_regrade_starts_no_regrade(call, canvas):
    """Canvas runs a regrade, with a notice to students, for any option it is sent."""
    await call("create_quiz_question", question=MC)
    canvas.quiz.update(published=True, unpublishable=False)
    for question, sent in (({**MC, "question_text": "<p>Pick one.</p>"}, False), (FLIPPED, True)):
        args = {"question_id": 101, "question": question, "regrade_option": "no_regrade"}
        preview = await call("update_quiz_question", **args)
        assert ("past attempts stay as they are" in preview) is not sent and ("was regraded" in preview) is sent
        await call("update_quiz_question", **args, confirmation_token=TOKEN_RE.search(preview).group(1))
        assert ("regrade_option" in canvas.writes()[-1][2]["question"]) is sent
