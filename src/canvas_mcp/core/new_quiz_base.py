"""Pieces that all New Quizzes question types share."""

import uuid
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from .quiz_question_schema import Feedback, Text, _Strict

OptionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
PlainText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000)]
Calculator = Literal["none", "basic", "scientific"]
Parts = dict[str, Any]


class _NewQuestion(_Strict):
    question_text: Text
    points: Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)]
    title: Annotated[str, Field(max_length=255)] | None = Field(default=None, description="Students don't see it")
    correct_feedback: Feedback | None = None
    incorrect_feedback: Feedback | None = None
    general_feedback: Feedback | None = None
    calculator: Calculator | None = None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _new_id() -> str:
    return str(uuid.uuid4())
