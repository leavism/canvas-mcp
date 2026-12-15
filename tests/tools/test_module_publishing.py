"""update_module previews what Canvas will publish or hide, and reports what it didn't.

``FakeCanvas`` follows canvas-lms (read 2026-12-14): the modules controller
applies ``published`` to every item, ContentTag#trigger_unpublish! keeps an
item published when its content can't be unpublished, and trigger_publish!
leaves files without usage rights and scheduled pages alone.
"""

import copy
import re
from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import Client, FastMCP

from canvas_mcp.core.write_outcome import RequestFailure, WriteOutcome

TOKEN_RE = re.compile(r"Confirmation token: (\S+)")


def item(id, type, title, published, **extra):
    return {"id": id, "type": type, "title": title, "published": published, "unpublishable": True, **extra}


class FakeCanvas:
    def __init__(self, live, items):
        self.live, self.items = live, items
        self.writes = 0
        self.fail_write = None
        self.fail_items = False

    async def request(self, method, endpoint, data=None, **kwargs):
        if method == "get":
            return {"id": 7, "name": "Week 10", "published": self.live}
        self.writes += 1
        form = dict(data)
        if "module[published]" in form:
            self.live = form["module[published]"] == "true"
            for i in self.items:
                blocked = i.get("no_rights") or i.get("publish_at") if self.live else not i["unpublishable"]
                if not blocked:
                    i["published"] = self.live
        if self.fail_write:
            return self.fail_write
        return {
            "id": 7, "name": "Week 10", "position": 1, "published": self.live,
            "publish_warning_items": [
                {"id": i["id"], "title": i["title"], "reason": "usage_rights_required" if i.get("no_rights") else "unknown"}
                for i in self.items if self.live and not i["published"]
            ],
        }

    async def paginate(self, endpoint, params=None, **kwargs):
        return {"error": "HTTP error: 500"} if self.fail_items else copy.deepcopy(self.items)


async def run(canvas, **arguments):
    from canvas_mcp.tools import modules

    mcp = FastMCP("t")
    modules.register_educator_module_tools(mcp)
    with patch.object(modules, "get_course_id", AsyncMock(return_value="1")), \
         patch.object(modules, "get_course_code", AsyncMock(return_value="CS 101")), \
         patch.object(modules, "make_canvas_request", side_effect=canvas.request), \
         patch.object(modules, "fetch_all_paginated_results", side_effect=canvas.paginate):
        async with Client(mcp) as client:
            result = await client.call_tool("update_module", {"course_identifier": "1", "module_id": 7, **arguments})
    return result.content[0].text


async def confirm(canvas, **arguments):
    preview = await run(canvas, **arguments)
    assert canvas.writes == 0, "the preview must not write"
    return preview, await run(canvas, **arguments, confirmation_token=TOKEN_RE.search(preview).group(1))


@pytest.mark.asyncio
async def test_publishing_names_the_drafts_it_would_open():
    canvas = FakeCanvas(True, [item(1, "Quiz", "Draft final", False), item(2, "Page", "Already live", True)])
    preview, done = await confirm(canvas, published=True)
    assert "Draft final" in preview and "Already live" not in preview and "UNTRUSTED CANVAS CONTENT" in preview
    assert "successfully" in done and "⚠️" not in done and canvas.items[0]["published"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["Quiz", "Assignment", "Discussion", "ExternalTool"])
async def test_publishing_a_hidden_module_names_published_work_it_releases(kind):
    exam = item(1, kind, "Final exam", True)
    preview, _ = await confirm(FakeCanvas(False, [exam, item(2, "SubHeader", "Readings", False)]), published=True)
    assert "Final exam" in preview and "already published" in preview and "Readings" in preview
    alone = FakeCanvas(False, [copy.deepcopy(exam)])
    assert "Final exam" in await run(alone, published=True) and alone.writes == 0


@pytest.mark.asyncio
async def test_unpublishing_says_what_stays_published():
    canvas = FakeCanvas(True, [item(1, "Quiz", "Midterm", True, unpublishable=False), item(2, "Page", "Notes", True)])
    preview, done = await confirm(canvas, published=False)
    hides, stays = preview.split("stay published")
    assert "Notes" in hides and "Midterm" not in hides and "Midterm" in stays
    assert "still published" in done and "Midterm" in done and "Notes" not in done
    # Nothing more can change, so repeating it doesn't loop on previews.
    again = await run(canvas, published=False)
    assert "PREVIEW" not in again and "Midterm" in again


@pytest.mark.asyncio
async def test_hiding_a_live_module_of_submitted_work_still_needs_a_yes():
    canvas = FakeCanvas(True, [item(1, "Quiz", "Midterm", True, unpublishable=False)])
    assert "PREVIEW" in await run(canvas, published=False) and canvas.writes == 0


@pytest.mark.asyncio
async def test_items_canvas_would_not_publish_are_named_with_the_reason():
    canvas = FakeCanvas(True, [item(1, "File", "reading.pdf", False, no_rights=True),
                               item(2, "Page", "Later", False, publish_at="2027-01-05T08:00:00Z")])
    preview, done = await confirm(canvas, published=True)
    assert "may stay unpublished" in preview
    assert "still unpublished" in done and "reading.pdf" in done and "usage rights required" in done and "Later" in done


@pytest.mark.asyncio
async def test_graded_work_is_never_cut_from_a_long_preview():
    items = [item(n, "Page", f"P{n}", False) for n in range(40)] + [item(99, "Quiz", "Final exam", False)]
    preview = await run(FakeCanvas(True, items), published=True)
    assert "Final exam" in preview and "and 10 more pages" in preview


@pytest.mark.asyncio
async def test_token_dies_when_the_items_change():
    canvas = FakeCanvas(True, [item(1, "Page", "A", False)])
    token = TOKEN_RE.search(await run(canvas, published=True)).group(1)
    canvas.items.append(item(2, "Quiz", "Added since", False))
    assert "❌" in await run(canvas, published=True, confirmation_token=token) and canvas.writes == 0


@pytest.mark.asyncio
async def test_nothing_to_warn_about_needs_no_preview():
    for canvas, arguments in (
        (FakeCanvas(True, [item(1, "Quiz", "Live", True)]), {"published": True, "name": "N"}),
        (FakeCanvas(False, [item(1, "Page", "Notes", True)]), {"published": True}),
        (FakeCanvas(False, []), {"published": True}),
        (FakeCanvas(True, [item(1, "Quiz", "Draft", False)]), {"name": "N"}),
    ):
        assert "successfully" in await run(canvas, **arguments) and canvas.writes == 1


@pytest.mark.asyncio
async def test_unchecked_items_stop_the_write_and_timeouts_say_maybe():
    canvas = FakeCanvas(True, [item(1, "Quiz", "Draft", False)])
    canvas.fail_items = True
    assert "Could not check" in await run(canvas, published=True) and canvas.writes == 0
    canvas.fail_items = False
    canvas.fail_write = RequestFailure("Request failed: ", WriteOutcome.MAY_HAVE_WRITTEN)
    _, done = await confirm(canvas, published=True)
    assert "may have been saved" in done and "successfully" not in done
