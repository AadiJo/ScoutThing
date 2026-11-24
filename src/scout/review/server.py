"""The local server behind `scout review`: one page that plays a run's overlay video beside
every claim its grade makes, and saves what the reviewer marks to `review.json`.

    serve(RunDir(Path("runs/Playoff_8")), host="0.0.0.0", port=8766)

Routes:
- `GET /` the page (`page.html`); `GET /video/overlay` and `GET /video/source` the two videos
  (range requests).
- `GET /api/session` video and match facts, field geometry, the grade's claims and the review.
- `PUT /api/claim` set the verdict, comment and score for one claim.
- `POST /api/mark` add a mark; `PUT /api/mark/<id>` change its text; `DELETE /api/mark/<id>`.

Every accepted write rewrites `review.json` atomically and answers with the whole review, so
the page never holds state the file does not.
"""

from __future__ import annotations

import json
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from scout.camera import Camera
from scout.games.rebuilt2026 import (
    ALLIANCE_ZONE_DEPTH_M,
    BUMPER_CENTER_HEIGHT_M,
    BUMPS,
    FIELD_LENGTH_M,
    FIELD_WIDTH_M,
    HUBS,
    TRENCHES,
    Rect,
)
from scout.run import RunDir
from scout.schemas.calibration import CornerCalibrations
from scout.schemas.common import VIEW_NAMES, ViewName
from scout.schemas.grade import DrivingKind, Grade
from scout.schemas.match import MatchInfo
from scout.schemas.review import ClaimGroup, ClaimReview, Mark, MarkKind, Review, Verdict
from scout.schemas.video import VideoInfo

PAGE = Path(__file__).with_name("page.html")
CHUNK = 1 << 20
INSTRUCTION = "Click the middle of the robot at bumper height, on the video or on the field map."

Reach = tuple[float, float]
"""Horizontal metres from a camera (near, far) within which a click is placed on the field."""


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimPut(_Body):
    """Body of `PUT /api/claim`."""

    claim: str
    verdict: Verdict | None
    comment: str = ""
    your_score: int | None = Field(default=None, ge=1, le=10)


class MarkPost(_Body):
    """Body of `POST /api/mark`: a `position` gives (u, v) from the video or (x, y) from the
    field map; a `note` gives neither."""

    t: float
    kind: MarkKind
    team: int | None = None
    u: float | None = None
    v: float | None = None
    x: float | None = None
    y: float | None = None
    text: str = ""


class MarkPut(_Body):
    """Body of `PUT /api/mark/<id>`."""

    text: str


class Claim(BaseModel):
    """One statement of the grade the reviewer can rule on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    group: ClaimGroup
    t: float | None
    t_end: float | None
    title: str
    text: str
    detail: str
    """What code computed for it: seconds, ruling, cost."""
    score: int | None = None


_KIND_SAYS: dict[DrivingKind, str] = {
    "turned_back": "It went onto a barrier toward home and turned back",
    "barrier_stop": "It stopped on a barrier",
    "barrier_stay": "It stayed on a barrier",
    "slow_crossing": "It crossed a barrier slowly",
    "loaded_trip": "It was out of its own zone while its hub was active",
}
"""How the page words each kind of driving line."""


def claims_of(grade: Grade, match: MatchInfo) -> list[Claim]:
    """Every claim of a grade, in the order the page lists them: scores, then the ledgers and
    episodes and notes by time, then auto."""
    out: list[Claim] = []
    for s in grade.skills:
        band = f"band {s.band[0]}-{s.band[1]}" if s.band else (s.null_reason or "")
        out.append(
            Claim(
                id=f"skill:{s.skill}",
                group="score",
                t=None,
                t_end=None,
                title=f"{s.skill}: {s.score if s.score is not None else 'not scored'}",
                text=s.summary,
                detail=f"{band}. {s.coverage}",
                score=s.score,
            )
        )
    calls = {c.line: c for c in grade.line_calls}
    timed: list[Claim] = []
    for d in grade.driving_ledger:
        c = calls.get(d.id)
        charged = c.charged_total_s if c else 0.0
        ruling = (c.call if c and c.call else "kept") if c else "kept"
        moved = (
            f" Another {d.split.seconds:g} s of it counts against handling defense."
            if d.split is not None and c is not None and d.lost_s - charged >= d.split.seconds
            else ""
        )
        timed.append(
            Claim(
                id=f"line:{d.id}",
                group="driving",
                t=d.t_start,
                t_end=d.t_end,
                title=f"{d.id} {d.kind}: charged {charged:g} s",
                text=f"{_KIND_SAYS[d.kind]} from {d.t_start:.1f} to {d.t_end:.1f} s. "
                f"{d.lost_s:g} s of its own active time went on it, and {charged:g} s is "
                f"charged to driving.{moved}",
                detail=f"default {d.default}, call {ruling}. {c.text if c else d.why} "
                f"Facts: {d.text}",
            )
        )
    for r in grade.readiness_ledger:
        c = calls.get(r.id)
        charged = c.charged_total_s if c else 0.0
        timed.append(
            Claim(
                id=f"line:{r.id}",
                group="readiness",
                t=r.t,
                t_end=r.t + max(r.late_s, 0.0),
                title=f"{r.id} {r.phase}: charged {charged:g} s",
                text=r.text,
                detail=f"late {r.late_s:g} s, default {r.default}. {r.why}",
            )
        )
    spans = {i.fact: (i.t_start, i.t_end) for i in grade.defense_items}
    for e in grade.episodes:
        ts = [spans[f] for f in e.facts if f in spans]
        who = str(e.other_team) if e.other_team is not None else "unidentified robot"
        timed.append(
            Claim(
                id="episode:" + "+".join(e.facts),
                group="defense",
                t=min(a for a, _ in ts) if ts else None,
                t_end=max(b for _, b in ts) if ts else None,
                title=f"{e.verdict} by {who}: cost {e.total_cost_s:g} s",
                text=e.text,
                detail=f"{', '.join(e.facts)}; identified by {e.identified_by}",
            )
        )
    for n in grade.notes:
        timed.append(
            Claim(
                id=f"note:{n.t:g}",
                group="note",
                t=n.t,
                t_end=None,
                title=f"{n.kind} ({n.clock} {n.period})",
                text=n.text,
                detail=", ".join(n.cites),
            )
        )
    out += sorted(timed, key=lambda c: (c.t is None, c.t or 0.0))
    out.append(
        Claim(
            id="auto",
            group="auto",
            t=match.auto_start_t,
            t_end=match.auto_end_t,
            title="auto (not scored)",
            text=grade.auto.text,
            detail=", ".join(grade.auto.cites),
        )
    )
    return out


def _rect(r: Rect) -> list[float]:
    return [r.x0, r.y0, r.x1, r.y1]


class Session:
    """The run one server reviews. Handler threads share it under `lock`."""

    def __init__(self, run: RunDir) -> None:
        self.run = run
        self.info = VideoInfo.load(run.video_json)
        self.match = MatchInfo.load(run.match_json)
        self.grade = Grade.load(run.grade_json)
        self.camera = Camera.load(run.calibration_json, "main")
        self.cameras: dict[ViewName, tuple[Camera, Reach | None]] = {"main": (self.camera, None)}
        if run.corner_calibration_json.exists():
            corners = CornerCalibrations.load(run.corner_calibration_json)
            for name, c in corners.views.items():
                self.cameras[name] = (Camera.from_calibration(c.camera), c.trusted_m)
        self.claims = claims_of(self.grade, self.match)
        self.lock = threading.Lock()
        if run.review_json.exists():
            self.review = Review.load(run.review_json)
            if self.review.video_sha256 != self.info.sha256:
                raise ValueError(f"{run.review_json} is for another video")
        else:
            self.review = Review(
                video_sha256=self.info.sha256,
                team=self.match.target_team,
                rubric_version=self.grade.rubric_version,
                claims=[],
                marks=[],
            )

    def view_of(self, u: float, v: float) -> ViewName | None:
        """The broadcast panel holding full-frame pixel (u, v)."""
        for name in VIEW_NAMES:
            r = self.match.views.get(name)
            if r and r.x <= u < r.x + r.w and r.y <= v < r.y + r.h:
                return name
        return None

    def _to_field(self, view: ViewName, u: float, v: float) -> tuple[float, float] | None:
        """Where a click on a camera panel is on the field at bumper height; None when the
        view is not calibrated, the ray misses the floor, or a corner camera is asked about a
        spot outside the distances it is trusted over (`CornerCalibration.trusted_m`)."""
        found = self.cameras.get(view)
        if found is None:
            return None
        cam, reach = found
        xy = cam.to_field(np.array([u, v]), z=BUMPER_CENTER_HEIGHT_M)
        if not np.isfinite(xy).all():
            return None
        x, y = float(xy[0]), float(xy[1])
        if reach is not None:
            d = float(np.hypot(x - cam.center[0], y - cam.center[1]))
            if not reach[0] <= d <= reach[1]:
                return None
        return x, y

    def _field_json(self) -> dict[str, object]:
        """Field outlines in metres, and the flips that turn the map so left and near on it
        are left and near in the main view (as the overlay's own map is turned)."""
        cam = self.camera
        mid = FIELD_WIDTH_M / 2
        ends = cam.project(np.array([[0.0, mid, 0.0], [FIELD_LENGTH_M, mid, 0.0]]))
        return {
            "length": FIELD_LENGTH_M,
            "width": FIELD_WIDTH_M,
            "zone_depth": ALLIANCE_ZONE_DEPTH_M,
            "hubs": {a: _rect(r) for a, r in HUBS.items()},
            "bumps": [_rect(r) for r in BUMPS],
            "trenches": [_rect(r) for r in TRENCHES],
            "flip_x": bool(ends[1, 0] < ends[0, 0]),
            "flip_y": bool(cam.center[1] > mid),
        }

    def session_json(self) -> dict[str, object]:
        """Everything the page needs at load."""
        m, i = self.match, self.info
        with self.lock:
            review = self.review.model_dump()
        return {
            "run": self.run.path.name,
            "review_path": str(self.run.review_json),
            "video": {
                "name": Path(i.source_path).name,
                "width": i.width,
                "height": i.height,
                "duration": i.duration_s,
            },
            "match": {
                "roster": [s.model_dump() for s in m.roster],
                "views": {k: v.model_dump() for k, v in m.views.items()},
                "target_team": m.target_team,
                "target_alliance": m.target_alliance,
                "phases": [p.model_dump() for p in m.phases],
            },
            "field": self._field_json(),
            "rubric_version": self.grade.rubric_version,
            "instruction": INSTRUCTION,
            "placed_views": {
                name: list(reach) if reach else None for name, (_, reach) in self.cameras.items()
            },
            "claims": [c.model_dump() for c in self.claims],
            "review": review,
        }

    def _save(self, review: Review) -> dict[str, object]:
        """Write the review and make it current. Call with `lock` held."""
        review.save(self.run.review_json)
        self.review = review
        return review.model_dump()

    def put_claim(self, body: ClaimPut) -> dict[str, object]:
        """Set or clear the reviewer's verdict on one claim. Raises ValueError for a claim the
        grade does not make."""
        claim = next((c for c in self.claims if c.id == body.claim), None)
        if claim is None:
            raise ValueError(f"the grade has no claim {body.claim!r}")
        if body.your_score is not None and claim.group != "score":
            raise ValueError("your_score is for score claims only")
        entry = ClaimReview(
            claim=claim.id,
            group=claim.group,
            t=claim.t,
            text=f"{claim.title}. {claim.text}",
            verdict=body.verdict,
            comment=body.comment.strip(),
            your_score=body.your_score,
        )
        empty = entry.verdict is None and not entry.comment and entry.your_score is None
        with self.lock:
            kept = [c for c in self.review.claims if c.claim != claim.id]
            order = [c.id for c in self.claims]
            rows = sorted(
                kept if empty else [*kept, entry],
                key=lambda c: order.index(c.claim) if c.claim in order else len(order),
            )
            return self._save(
                self.review.model_copy(
                    update={"claims": rows, "rubric_version": self.grade.rubric_version}
                )
            )

    def post_mark(self, body: MarkPost) -> dict[str, object]:
        """Add a mark. A position clicked on the video is placed in its camera panel and, on
        a calibrated view, projected to the field at bumper height (`_to_field`). Raises ValueError
        for a time, team, pixel or field point outside the match."""
        if not 0 <= body.t <= self.info.duration_s:
            raise ValueError(f"t {body.t} is outside the video")
        if body.team is not None and body.team not in {s.team for s in self.match.roster}:
            raise ValueError(f"team {body.team} is not in this match's roster")
        view: ViewName | None = None
        u, v, x, y = body.u, body.v, body.x, body.y
        if body.kind == "note":
            if not body.text.strip():
                raise ValueError("a note needs text")
            u = v = x = y = None
        elif u is not None and v is not None:
            view = self.view_of(u, v)
            if view is None:
                raise ValueError(f"pixel ({u:.0f}, {v:.0f}) is in no camera panel")
            x, y = self._to_field(view, u, v) or (None, None)
        elif x is not None and y is not None:
            if not (0 <= x <= FIELD_LENGTH_M and 0 <= y <= FIELD_WIDTH_M):
                raise ValueError(f"({x:.1f}, {y:.1f}) m is off the field")
            u = v = None
        else:
            raise ValueError("a position needs (u, v) or (x, y)")
        if body.kind == "position" and body.team is None:
            raise ValueError("a position needs the team it marks")

        def r(n: float | None, digits: int) -> float | None:
            return None if n is None else round(n, digits)

        with self.lock:
            mark = Mark(
                id=max((m.id for m in self.review.marks), default=0) + 1,
                t=round(body.t, 3),
                kind=body.kind,
                team=body.team,
                view=view,
                u=r(u, 1),
                v=r(v, 1),
                x=r(x, 2),
                y=r(y, 2),
                text=body.text.strip(),
            )
            marks = sorted([*self.review.marks, mark], key=lambda m: (m.t, m.id))
            return self._save(self.review.model_copy(update={"marks": marks}))

    def put_mark(self, mark_id: int, body: MarkPut) -> dict[str, object]:
        """Change a mark's text. Raises ValueError for an unknown mark."""
        with self.lock:
            if all(m.id != mark_id for m in self.review.marks):
                raise ValueError(f"no mark {mark_id}")
            marks = [
                m.model_copy(update={"text": body.text.strip()}) if m.id == mark_id else m
                for m in self.review.marks
            ]
            return self._save(self.review.model_copy(update={"marks": marks}))

    def delete_mark(self, mark_id: int) -> dict[str, object]:
        """Remove a mark. Raises ValueError for an unknown mark."""
        with self.lock:
            marks = [m for m in self.review.marks if m.id != mark_id]
            if len(marks) == len(self.review.marks):
                raise ValueError(f"no mark {mark_id}")
            return self._save(self.review.model_copy(update={"marks": marks}))


def _handler(session: Session) -> type[BaseHTTPRequestHandler]:
    videos = {"/video/overlay": session.run.overlay, "/video/source": session.run.video}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path in videos:
                self._video(videos[path].resolve())
            elif path == "/api/session":
                self._json(HTTPStatus.OK, session.session_json())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": f"no route {path}"})

        def do_PUT(self) -> None:
            self._write("PUT")

        def do_POST(self) -> None:
            self._write("POST")

        def do_DELETE(self) -> None:
            self._write("DELETE")

        def _write(self, method: str) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            mark = re.fullmatch(r"/api/mark/(\d+)", self.path)
            try:
                if method == "PUT" and self.path == "/api/claim":
                    result = session.put_claim(ClaimPut.model_validate_json(raw))
                elif method == "POST" and self.path == "/api/mark":
                    result = session.post_mark(MarkPost.model_validate_json(raw))
                elif method == "PUT" and mark:
                    result = session.put_mark(int(mark[1]), MarkPut.model_validate_json(raw))
                elif method == "DELETE" and mark:
                    result = session.delete_mark(int(mark[1]))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": f"no route {self.path}"})
                    return
            except (ValidationError, ValueError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            else:
                self._json(HTTPStatus.OK, result)

        def _json(self, status: HTTPStatus, obj: object) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _video(self, path: Path) -> None:
            """Serve a video file, honouring a single `Range: bytes=a-b` request."""
            size = path.stat().st_size
            start, end = 0, size - 1
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            partial = bool(m and (m[1] or m[2]))
            if m and partial:
                if m[1]:
                    start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
                else:
                    start = max(0, size - int(m[2]))
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0 and (buf := f.read(min(CHUNK, left))):
                        self.wfile.write(buf)
                        left -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    return Handler


def serve(run: RunDir, host: str, port: int) -> None:
    """Serve the page until Ctrl+C. Refuses a review file made on another video."""
    session = Session(run)
    server = ThreadingHTTPServer((host, port), _handler(session))
    server.daemon_threads = True
    r = session.review
    print(
        f"review file: {run.review_json} ({len(r.claims)} claims ruled, {len(r.marks)} marks)",
        flush=True,
    )
    print(
        f"review at http://localhost:{port}/ (listening on {host}:{port}; Ctrl+C stops)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
