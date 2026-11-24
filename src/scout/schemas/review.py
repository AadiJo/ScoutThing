"""`review.json`: what a person marked while checking a run's grade against the video.

Written by `scout review`. Two kinds of record: a verdict on a claim the grade makes, and a
mark the reviewer placed (where a robot really was, or a note at a moment).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from scout.schemas.common import StageFile, ViewName

Verdict = Literal["agree", "disagree", "unsure"]
ClaimGroup = Literal["score", "driving", "readiness", "defense", "note", "auto"]
MarkKind = Literal["position", "note"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClaimReview(_Model):
    """The reviewer's verdict on one claim of the grade."""

    claim: str
    """Stable id of the claim: `skill:driving`, `line:D2`, `episode:contact-13+contact-14`,
    `note:150.0`, `auto`."""
    group: ClaimGroup
    t: float | None
    """Video seconds the claim is about; None for a whole-match claim."""
    text: str
    """The claim as the reviewer saw it, so the verdict still reads after a regrade."""
    verdict: Verdict | None
    comment: str
    your_score: int | None
    """Score claims only: the score the reviewer would give, 1 to 10."""


class Mark(_Model):
    """Something the reviewer placed at a moment of the video."""

    id: int
    t: float
    kind: MarkKind
    team: int | None
    """`position`: the robot marked. `note`: the team the note is about, if any."""
    view: ViewName | None
    """`position` clicked on the video: the camera panel holding the click."""
    u: float | None
    v: float | None
    """`position` clicked on the video: full-frame pixels of the robot's bumper centre."""
    x: float | None
    y: float | None
    """`position`: field metres. Projected from (u, v) through the view's calibration, or
    clicked on the page's field map; None for a click on a view that is not calibrated, or
    on a corner camera outside the distances it is trusted over."""
    text: str


class Review(StageFile):
    """A person's check of one run's grade."""

    schema_version: Literal[1] = 1
    video_sha256: str
    team: int
    rubric_version: str
    """Rubric of the grade last reviewed."""
    claims: list[ClaimReview]
    marks: list[Mark]
