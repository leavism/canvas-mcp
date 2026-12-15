"""Report a failed Canvas write: refused with the reason, or possibly saved."""

import json
import re
from typing import Any

from .untrusted_content import fence_untrusted_inline, format_canvas_error
from .write_confirmation import unconfirmed_write_warning
from .write_outcome import NO_WRITE_STATUSES, RequestFailure, WriteOutcome


def may_have_written(response: Any) -> bool:
    """True for a timeout, 5xx or similar reply to a request that was sent."""
    return isinstance(response, RequestFailure) and response.outcome is WriteOutcome.MAY_HAVE_WRITTEN


def rejection_reason(error: str, secrets: tuple[str | None, ...] = ()) -> str | None:
    """Canvas's own explanation of a refused write, fenced and without secrets.

    403 is included because Canvas uses it for more than permissions, e.g. a
    due date in a closed grading period.
    """
    match = re.match(r"HTTP error: (?:400|403|422), (?:Details|Text): (.*)", error, re.DOTALL)
    if not match:
        return None
    reason = match.group(1)
    for secret in filter(None, secrets):
        # The reply is shown as str(dict), which may escape quotes and backslashes.
        escaped = secret.replace("\\", "\\\\").replace("'", "\\'")
        for form in sorted({secret, repr(secret)[1:-1], json.dumps(secret)[1:-1], escaped}, key=len, reverse=True):
            reason = reason.replace(form, "[access code]")
    return fence_untrusted_inline(" ".join(reason.split())[:300], "Canvas error")


def write_failure(
    action: str,
    what: str,
    response: Any,
    facts: dict[str, Any],
    *,
    secrets: tuple[str | None, ...] = (),
    maybe: str = "It may have been saved. Read the quiz or its list again before you retry.",
) -> str:
    """``action`` completes "Error ..."; ``what`` completes "Could not confirm ...".

    A timeout or a 5xx doesn't show that nothing happened, and repeating a
    create after one can make a duplicate.
    """
    error = str(response.get("error")) if isinstance(response, dict) else "unexpected response from Canvas"
    status = re.match(r"HTTP error: (\d{3})(?!\d)", error)
    if isinstance(response, RequestFailure):
        refused = not may_have_written(response)
    else:
        refused = bool(status and int(status.group(1)) in NO_WRITE_STATUSES)
    if refused:
        reason = rejection_reason(error, secrets)
        return f"Error {action}: {format_canvas_error(error)}" + (f"\n  Reason: {reason}" if reason else "")
    return unconfirmed_write_warning(
        what, {**facts, "Reason": status.group(0) if status else "no usable answer from Canvas"}, maybe
    )
