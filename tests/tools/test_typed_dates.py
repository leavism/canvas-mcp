"""Dates a person types reach Canvas as the day and time they meant.

A date without a zone used to be read as UTC, so "due 2026-12-18" became
Dec 17, 4 PM in Los Angeles, and the module tools dropped a date they could
not read, so a module meant to unlock later opened at once.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import FastMCP

from canvas_mcp.core import dates
from canvas_mcp.tools import assignments, discussions, modules, quizzes

END, START = "2026-12-18T23:59:59-08:00", "2026-12-18T00:00:00-08:00"
CASES = [
    # module, registrars, tool, positional args, argument, sent key, expected for "2026-12-18"
    (assignments, ["register_educator_assignment_tools"], "create_assignment", ("1", "HW"), "due_at", "due_at", END),
    (assignments, ["register_educator_assignment_tools"], "create_assignment", ("1", "HW"), "unlock_at", "unlock_at", START),
    (assignments, ["register_educator_assignment_tools"], "create_assignment", ("1", "HW"), "lock_at", "lock_at", END),
    (assignments, ["register_educator_assignment_tools"], "update_assignment", ("1", 5), "due_at", "due_at", END),
    (assignments, ["register_educator_assignment_tools"], "update_assignment", ("1", 5), "unlock_at", "unlock_at", START),
    (assignments, ["register_educator_assignment_tools"], "update_assignment", ("1", 5), "lock_at", "lock_at", END),
    (discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
     "create_discussion_topic", ("1", "T", "M"), "delayed_post_at", "delayed_post_at", START),
    (discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
     "create_discussion_topic", ("1", "T", "M"), "lock_at", "lock_at", END),
    (discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
     "create_announcement", ("1", "T", "M"), "delayed_post_at", "delayed_post_at", START),
    (discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
     "create_announcement", ("1", "T", "M"), "lock_at", "lock_at", END),
    (discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
     "update_discussion_topic", ("1", 5), "delayed_post_at", "delayed_post_at", START),
    (discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
     "update_discussion_topic", ("1", 5), "lock_at", "lock_at", END),
    (modules, ["register_educator_module_tools"], "create_module", ("1", "W1"), "unlock_at", "module[unlock_at]", START),
    (modules, ["register_educator_module_tools"], "update_module", ("1", 5), "unlock_at", "module[unlock_at]", START),
    (quizzes, ["register_educator_quiz_tools"], "create_quiz", ("1", "Q"), "due_at", "due_at", END),
    (quizzes, ["register_educator_quiz_tools"], "create_quiz", ("1", "Q"), "unlock_at", "unlock_at", START),
    (quizzes, ["register_educator_quiz_tools"], "create_quiz", ("1", "Q"), "lock_at", "lock_at", END),
]


@pytest.fixture(autouse=True)
def pacific(monkeypatch):
    from canvas_mcp.core import config as config_module

    monkeypatch.setenv("TIMEZONE", "America/Los_Angeles")
    monkeypatch.setattr(config_module, "_config", None)
    monkeypatch.setattr(dates, "_tz_cache", {})


def _sent(request) -> list[dict]:
    """Flattened bodies of every write."""
    bodies = []
    for call in request.call_args_list:
        data = call.kwargs.get("data")
        if call.args[0] == "get" or data is None:
            continue
        flat = dict(data) if isinstance(data, list) else dict(data)
        for wrapper in ("assignment", "quiz"):
            if isinstance(flat.get(wrapper), dict):
                flat.update(flat.pop(wrapper))
        bodies.append(flat)
    return bodies


async def _run(module, registrars, tool, args, **kwargs):
    captured: dict = {}
    mcp = FastMCP("t")
    original = mcp.tool

    def capture(*a, **k):
        decorate = original(*a, **k)
        return lambda fn: (captured.__setitem__(fn.__name__, fn), decorate(fn))[1]

    mcp.tool = capture
    for registrar in registrars:
        getattr(module, registrar)(mcp)
    reply = {"id": 5, "title": "T", "name": "N", "is_announcement": True, "published": False, "message": "M"}
    request = AsyncMock(return_value=reply)
    patches = [patch.object(module, "make_canvas_request", request),
               patch.object(module, "fetch_all_paginated_results", AsyncMock(return_value=[])),
               patch.object(module, "get_course_code", AsyncMock(return_value="CS 101"))]
    if hasattr(module, "get_course_id"):
        patches.append(patch.object(module, "get_course_id", AsyncMock(return_value="1")))
    if hasattr(module, "resolve_numeric_course_id"):
        patches.append(patch.object(module, "resolve_numeric_course_id", AsyncMock(return_value=("1", None))))
    for p in patches:
        p.start()
    try:
        return await captured[tool](*args, **kwargs), _sent(request)
    finally:
        for p in patches:
            p.stop()


IDS = [f"{c[2]}-{c[4]}" for c in CASES]


@pytest.mark.asyncio
@pytest.mark.parametrize("module, registrars, tool, args, argument, key, expected", CASES, ids=IDS)
async def test_a_date_alone_means_that_local_day(module, registrars, tool, args, argument, key, expected):
    _, sent = await _run(module, registrars, tool, args, **{argument: "2026-12-18"})
    assert [b[key] for b in sent if key in b] == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("module, registrars, tool, args, argument, key, expected", CASES, ids=IDS)
async def test_a_time_without_a_zone_is_local_and_a_zone_is_kept(module, registrars, tool, args, argument, key, expected):
    _, sent = await _run(module, registrars, tool, args, **{argument: "2026-12-18T17:30:00"})
    assert [b[key] for b in sent if key in b] == ["2026-12-18T17:30:00-08:00"]
    _, sent = await _run(module, registrars, tool, args, **{argument: "2026-12-18T17:30:00Z"})
    assert [b[key] for b in sent if key in b] == ["2026-12-18T17:30:00+00:00"]


@pytest.mark.asyncio
@pytest.mark.parametrize("module, registrars, tool, args, argument, key, expected", CASES, ids=IDS)
async def test_an_unreadable_date_writes_nothing(module, registrars, tool, args, argument, key, expected):
    result, sent = await _run(module, registrars, tool, args, **{argument: "next friday"})
    assert sent == []
    assert "Invalid date" in result and argument in result


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["create_announcement", "create_discussion_topic", "update_discussion_topic"])
async def test_posts_show_the_schedule_canvas_stored(tool):
    args = ("1", 5) if tool.startswith("update") else ("1", "T", "M")
    result, _ = await _run(discussions, ["register_shared_discussion_tools", "register_educator_discussion_tools"],
                           tool, args, delayed_post_at="2026-12-18", lock_at="2026-12-20")
    # The stubbed reply has no dates: say so instead of implying they were kept.
    assert "Posts: not returned by Canvas" in result and "Locks: not returned by Canvas" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("module, registrars, tool, args, argument, key, expected",
                         [c for c in CASES if c[4] in ("due_at", "lock_at")],
                         ids=[i for i, c in zip(IDS, CASES, strict=True) if c[4] in ("due_at", "lock_at")])
async def test_a_midnight_deadline_writes_nothing(module, registrars, tool, args, argument, key, expected):
    result, sent = await _run(module, registrars, tool, args, **{argument: "2026-12-19T00:00"})
    assert sent == [] and "midnight" in result


TOPICS = ["register_shared_discussion_tools", "register_educator_discussion_tools"]


async def _update_topic(topic, **kwargs):
    async def request(method, endpoint, data=None, **_):
        sent.extend([data] if method == "put" else [])
        return {**topic, **(data or {})}

    sent: list = []
    captured: dict = {}
    mcp = FastMCP("t")
    original = mcp.tool
    mcp.tool = lambda *a, **k: (lambda fn: (captured.__setitem__(fn.__name__, fn), original(*a, **k)(fn))[1])
    for registrar in TOPICS:
        getattr(discussions, registrar)(mcp)
    with patch.object(discussions, "make_canvas_request", side_effect=request), \
         patch.object(discussions, "get_course_code", AsyncMock(return_value="CS 101")), \
         patch.object(discussions, "get_course_id", AsyncMock(return_value="1")):
        return await captured["update_discussion_topic"]("1", 5, **kwargs), sent


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"find": "Hi", "replace": "Hello"}])
async def test_a_lock_date_keeps_a_draft_discussion_a_draft(extra):
    """Canvas publishes a draft whose dates change (process_future_date_parameters)."""
    draft = {"id": 5, "title": "T", "message": "Hi", "published": False}
    _, sent = await _update_topic(draft, lock_at="2026-12-20", **extra)
    assert sent[0]["published"] is False and "lock_at" in sent[0]
    for topic, arguments in (
        ({**draft, "published": True}, {"lock_at": "2026-12-20"}),
        ({**draft, "is_announcement": True}, {"lock_at": "2026-12-20"}),
        (draft, {"delayed_post_at": "2026-12-18"}),
    ):
        _, sent = await _update_topic(topic, **arguments)
        assert "published" not in sent[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", ["lock_at", "delayed_post_at"])
async def test_dates_on_a_graded_discussion_are_sent_to_the_assignment(argument):
    graded = {"id": 5, "title": "T", "message": "Hi", "published": True, "assignment_id": 77}
    result, sent = await _update_topic(graded, **{argument: "2026-12-20"})
    assert sent == [] and "assignment 77" in result and "update_assignment" in result
    _, sent = await _update_topic(graded, title="New")
    assert sent == [{"title": "New"}]
