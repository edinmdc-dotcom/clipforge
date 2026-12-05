"""Step 3: cut a highlight and reframe it to 1080x1920 (9:16).

Analysis pass (5 fps, low resolution):
  * detect faces (MediaPipe face detector; OpenCV Haar cascade as fallback),
  * follow each face across samples (nearest-centre tracking),
  * pick the active speaker = the face whose mouth region moves most,
    with hysteresis so the camera does not flicker between people,
  * smooth the horizontal crop centre (dead-zone + easing), hard-cut when the
    active speaker changes, and fall back to a blurred-background "fit" layout
    when no face is visible.

Render pass: ffmpeg decodes the segment at 30 fps -> numpy crops/composes each
frame -> ffmpeg encodes H.264 + AAC. Nothing is mirrored or flipped.
"""

from __future__ import annotations

import logging
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import FPS, OUT_H, OUT_W

log = logging.getLogger(__name__)

ANALYSIS_FPS = 10
ANALYSIS_W = 960
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
SPEAKER_SWITCH_S = 1.2  # a new speaker must dominate this long before we cut
FACE_GAP_HOLD_S = 1.0  # keep framing through short detection drop-outs
FIT_MIN_S = 1.5  # minimum length of a no-face (blurred fit) stretch
DEAD_ZONE = 0.04  # ignore centre moves smaller than this (fraction of width)
EASE = 0.15  # per-sample easing toward the target centre
SCENE_CUT_DIFF = 0.18  # mean abs difference of tiny grey thumbnails that counts as a scene cut


# --------------------------------------------------------------------------- #
# ffmpeg helpers
# --------------------------------------------------------------------------- #


def probe(video: Path) -> tuple[int, int, float]:
    """Return (width, height, duration) of the first video stream."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "default=nw=1", str(video),
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    vals = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    return int(vals["width"]), int(vals["height"]), float(vals.get("duration", 0) or 0)


def has_audio(video: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    ).stdout
    return bool(out.strip())


def _decode(video: Path, start: float, dur: float, vf: str, w: int, h: int):
    """Yield RGB frames of the segment, processed by filter `vf`."""
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
        "-i", str(video), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


# --------------------------------------------------------------------------- #
# Face detection
# --------------------------------------------------------------------------- #


@dataclass
class Face:
    cx: float  # centre, normalised 0..1
    cy: float
    w: float  # size, normalised
    h: float
    mouth: tuple[float, float]  # normalised mouth centre


class FaceDetector:
    """MediaPipe face detector with an OpenCV Haar-cascade fallback."""

    def __init__(self, models_dir: Path):
        self._mp = None
        self._haar = None
        try:
            from mediapipe import Image, ImageFormat
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            model = models_dir / "blaze_face_short_range.tflite"
            if not model.is_file():
                models_dir.mkdir(parents=True, exist_ok=True)
                log.info("Downloading MediaPipe face model -> %s", model)
                urllib.request.urlretrieve(FACE_MODEL_URL, model)
            opts = vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.IMAGE,
                # 0.65 rejects back-of-head / profile false positives (~0.55-0.6).
                min_detection_confidence=0.65,
            )
            self._mp = vision.FaceDetector.create_from_options(opts)
            self._mp_image = (Image, ImageFormat)
            log.info("Face detection: MediaPipe")
        except Exception as exc:  # pragma: no cover - depends on the install
            log.warning("MediaPipe unavailable (%s); falling back to OpenCV Haar cascade", exc)
            path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(str(path))

    def close(self) -> None:
        if self._mp is not None:
            self._mp.close()
            self._mp = None

    def _detect_mp(self, rgb: np.ndarray, x_off: int, full_w: int, full_h: int) -> list[Face]:
        Image, ImageFormat = self._mp_image
        th, tw = rgb.shape[:2]
        res = self._mp.detect(Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        faces = []
        for d in res.detections:
            bb = d.bounding_box
            kp = d.keypoints
            if len(kp) > 3:  # keypoint 3 = mouth centre (normalised to the tile)
                mouth = ((kp[3].x * tw + x_off) / full_w, kp[3].y * th / full_h)
            else:
                mouth = ((bb.origin_x + x_off + bb.width / 2) / full_w, (bb.origin_y + bb.height * 0.78) / full_h)
            faces.append(Face(
                cx=(bb.origin_x + x_off + bb.width / 2) / full_w, cy=(bb.origin_y + bb.height / 2) / full_h,
                w=bb.width / full_w, h=bb.height / full_h, mouth=mouth))
        return faces

    def detect(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        faces: list[Face] = []
        if self._mp is not None:
            # The short-range model wants faces that fill a good part of its input.
            # In wide shots faces are small, so also run it on overlapping square
            # tiles (left / centre / right) and merge duplicates.
            faces = self._detect_mp(rgb, 0, w, h)
            if w > h * 1.2:
                for x0 in sorted({0, (w - h) // 2, w - h}):
                    faces += self._detect_mp(rgb[:, x0 : x0 + h], x0, w, h)
            faces = _merge(faces)
        else:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            for x, y, fw, fh in self._haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40)):
                faces.append(Face(
                    cx=(x + fw / 2) / w, cy=(y + fh / 2) / h, w=fw / w, h=fh / h,
                    mouth=((x + fw / 2) / w, (y + fh * 0.78) / h)))
        # Ignore tiny background faces.
        return [f for f in faces if f.h >= 0.05]


def _merge(faces: list[Face]) -> list[Face]:
    """Drop duplicate detections of the same face (from overlapping tiles)."""
    kept: list[Face] = []
    for f in sorted(faces, key=lambda f: -f.h):
        if all(abs(f.cx - k.cx) > k.w * 0.5 or abs(f.cy - k.cy) > k.h * 0.5 for k in kept):
            kept.append(f)
    return kept


# --------------------------------------------------------------------------- #
# Analysis -> plan
# --------------------------------------------------------------------------- #


@dataclass
class Track:
    id: int
    cx: float
    cy: float
    size: float
    last_seen: int
    activity: float = 0.0
    prev_mouth: np.ndarray | None = None
    first_seen: int = 0
    hits: int = 0

    @property
    def reliability(self) -> float:
        """Fraction of samples since it first appeared in which this face was detected."""
        return self.hits / max(1, self.last_seen - self.first_seen + 1)


@dataclass
class Plan:
    """Per-sample framing decisions at ANALYSIS_FPS, relative to clip start."""

    times: list[float] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)  # "track" | "fit"
    centers: list[float] = field(default_factory=list)  # crop centre x, 0..1
    cuts: list[float] = field(default_factory=list)  # hard cuts (s from clip start)

    def at(self, t: float) -> tuple[str, float]:
        if not self.times:
            return "fit", 0.5
        i = min(int(t * ANALYSIS_FPS), len(self.times) - 1)
        if self.modes[i] == "fit":
            return "fit", 0.5
        # Linear interpolation between samples inside a continuous shot.
        j = min(i + 1, len(self.times) - 1)
        if self.modes[j] != "track" or any(self.times[i] < c <= self.times[j] for c in self.cuts):
            return "track", self.centers[i]
        a = (t - self.times[i]) * ANALYSIS_FPS
        a = min(max(a, 0.0), 1.0)
        return "track", self.centers[i] * (1 - a) + self.centers[j] * a


def _mouth_patch(gray: np.ndarray, f: Face) -> np.ndarray:
    h, w = gray.shape
    mw, mh = max(4, int(f.w * w * 0.6)), max(4, int(f.h * h * 0.3))
    x, y = int(f.mouth[0] * w - mw / 2), int(f.mouth[1] * h - mh / 2)
    x, y = max(0, x), max(0, y)
    patch = gray[y : y + mh, x : x + mw]
    if patch.size == 0:
        return np.zeros((12, 24), np.float32)
    return cv2.resize(patch, (24, 12)).astype(np.float32)


def analyze(video: Path, start: float, end: float, detector: FaceDetector) -> Plan:
    src_w, src_h, _ = probe(video)
    aw = ANALYSIS_W
    ah = int(round(src_h * aw / src_w / 2) * 2)
    vf = f"fps={ANALYSIS_FPS},scale={aw}:{ah}"

    tracks: list[Track] = []
    next_id = 0
    samples: list[tuple[float, list[Track]]] = []  # visible tracks per sample
    scene_cuts: set[int] = set()
    prev_thumb = None
    for idx, frame in enumerate(_decode(video, start, end - start, vf, aw, ah)):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if prev_thumb is not None and float(np.mean(np.abs(thumb - prev_thumb))) > SCENE_CUT_DIFF:
            scene_cuts.add(idx)
        prev_thumb = thumb
        visible: list[Track] = []
        for f in detector.detect(frame):
            # Associate with the nearest live track.
            best, best_d = None, 0.15
            for tr in tracks:
                d = abs(tr.cx - f.cx) + abs(tr.cy - f.cy)
                if idx - tr.last_seen <= ANALYSIS_FPS * 2 and d < best_d and tr not in visible:
                    best, best_d = tr, d
            if best is None:
                best = Track(id=next_id, cx=f.cx, cy=f.cy, size=f.h, last_seen=idx, first_seen=idx)
                next_id += 1
                tracks.append(best)
            patch = _mouth_patch(gray, f)
            if best.prev_mouth is not None and best.last_seen == idx - 1:
                motion = float(np.mean(np.abs(patch - best.prev_mouth))) / 255.0
            else:
                motion = 0.0
            best.activity = 0.7 * best.activity + 0.3 * motion  # EMA over ~1 s
            best.prev_mouth = patch
            best.cx, best.cy, best.size, best.last_seen = f.cx, f.cy, f.h, idx
            best.hits += 1
            visible.append(best)
        samples.append((idx / ANALYSIS_FPS, [Track(**vars(t)) for t in visible]))

    crop_frac = min(1.0, (src_h * 9 / 16) / src_w)  # crop width as a fraction of source width
    return build_plan(samples, crop_frac, scene_cuts)


def build_plan(
    samples: list[tuple[float, list[Track]]], crop_frac: float, scene_cuts: set[int] | None = None
) -> Plan:
    """Turn per-sample visible tracks into smoothed framing decisions.

    `scene_cuts` holds sample indices where the source video cuts to a new shot:
    framing never carries over a cut, and a speaker change at a cut is immediate.
    """
    scene_cuts = scene_cuts or set()
    plan = Plan()
    if crop_frac >= 0.999:  # source is already vertical-ish: always fit
        for t, _ in samples:
            plan.times.append(t)
            plan.modes.append("fit")
            plan.centers.append(0.5)
        return plan

    # 1. Raw active speaker per sample.
    raw: list[Track | None] = []
    for _, vis in samples:
        if not vis:
            raw.append(None)
        elif len(vis) == 1:
            raw.append(vis[0])
        else:
            top = max(vis, key=lambda tr: (tr.activity, tr.size))
            # When nobody clearly talks, prefer the most consistently detected
            # face (flickering detections are usually false positives), then size.
            if top.activity < 0.004:
                top = max(vis, key=lambda tr: (round(tr.reliability, 1), tr.size))
            raw.append(top)

    # 2. Hold through short gaps.
    hold = int(FACE_GAP_HOLD_S * ANALYSIS_FPS)
    last, last_i = None, -10**9
    for i, tr in enumerate(raw):
        if i in scene_cuts:
            last = None
        if tr is not None:
            last, last_i = tr, i
        elif last is not None and i - last_i <= hold:
            raw[i] = last

    # 3. Speaker hysteresis: switch only after the new speaker dominates long enough.
    need = int(SPEAKER_SWITCH_S * ANALYSIS_FPS)
    chosen: list[int | None] = []
    cur: int | None = None
    pending, pending_n = None, 0
    for tr in raw:
        tid = tr.id if tr else None
        if cur is None or tid is None or len(chosen) in scene_cuts:
            cur, pending, pending_n = tid, None, 0
        elif tid != cur:
            pending_n = pending_n + 1 if tid == pending else 1
            pending = tid
            if pending_n >= need:
                cur, pending, pending_n = tid, None, 0
        else:
            pending, pending_n = None, 0
        chosen.append(cur)

    # 4. Short no-face stretches between faces are absorbed (avoid flashes of "fit").
    fit_min = int(FIT_MIN_S * ANALYSIS_FPS)
    i = 0
    while i < len(chosen):
        if chosen[i] is None:
            j = i
            while j < len(chosen) and chosen[j] is None:
                j += 1
            crosses_cut = any(k in scene_cuts for k in range(i, j + 1))
            if 0 < i and j < len(chosen) and j - i < fit_min and not crosses_cut:
                for k in range(i, j):
                    chosen[k] = chosen[i - 1]
            i = j
        else:
            i += 1

    # 5. Target centres, clamped so the crop stays inside the frame.
    half = crop_frac / 2
    pos: dict[int, float] = {}
    for (_, vis), tr in zip(samples, raw):
        for v in vis:
            pos[v.id] = v.cx
        if tr is not None:
            pos.setdefault(tr.id, tr.cx)

    center = 0.5
    prev_id: int | None | str = "start"
    for idx, ((t, vis), tid) in enumerate(zip(samples, chosen)):
        for v in vis:
            pos[v.id] = v.cx
        mode = "track" if tid is not None else "fit"
        target = min(max(pos.get(tid, 0.5), half), 1 - half) if tid is not None else 0.5
        if tid != prev_id:
            if idx > 0:
                plan.cuts.append(t)
            center = target  # hard cut: jump straight to the new subject
        elif abs(target - center) > DEAD_ZONE:
            center += (target - center) * EASE
        prev_id = tid
        plan.times.append(t)
        plan.modes.append(mode)
        plan.centers.append(min(max(center, half), 1 - half))
    return plan


# --------------------------------------------------------------------------- #
# Render the reframed base clip
# --------------------------------------------------------------------------- #


def _compose_fit(frame: np.ndarray) -> np.ndarray:
    """Whole frame centred over a blurred, darkened fill of itself."""
    h, w = frame.shape[:2]
    # Background: centre 9:16 crop, heavily blurred.
    bw = min(w, int(h * 9 / 16))
    x0 = (w - bw) // 2
    bg = cv2.resize(frame[:, x0 : x0 + bw], (OUT_W // 8, OUT_H // 8), interpolation=cv2.INTER_AREA)
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    bg = cv2.resize(bg, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    bg = (bg.astype(np.float32) * 0.55).astype(np.uint8)
    # Foreground: full frame scaled to the output width.
    fh = int(round(h * OUT_W / w))
    if fh > OUT_H:
        fg = cv2.resize(frame, (int(w * OUT_H / h), OUT_H), interpolation=cv2.INTER_AREA)
        x = (OUT_W - fg.shape[1]) // 2
        bg[:, x : x + fg.shape[1]] = fg
    else:
        fg = cv2.resize(frame, (OUT_W, fh), interpolation=cv2.INTER_AREA)
        y = (OUT_H - fh) // 2
        bg[y : y + fh] = fg
    return bg


def _compose_track(frame: np.ndarray, cx: float) -> np.ndarray:
    h, w = frame.shape[:2]
    cw = min(w, int(round(h * 9 / 16)))
    x0 = int(round(cx * w - cw / 2))
    x0 = min(max(x0, 0), w - cw)
    crop = frame[:, x0 : x0 + cw]
    interp = cv2.INTER_AREA if h >= OUT_H else cv2.INTER_CUBIC
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=interp)


def render_base(video: Path, start: float, end: float, plan: Plan, out: Path) -> None:
    """Write the reframed 1080x1920 / 30 fps / H.264 + AAC clip to `out`."""
    src_w, src_h, _ = probe(video)
    dur = end - start
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-",
    ]
    if has_audio(video):
        enc += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video), "-map", "0:v", "-map", "1:a",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    enc += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-r", str(FPS), "-shortest", "-movflags", "+faststart", str(out)]
    encoder = subprocess.Popen(enc, stdin=subprocess.PIPE)
    try:
        for n, frame in enumerate(_decode(video, start, dur, f"fps={FPS}", src_w, src_h)):
            mode, cx = plan.at(n / FPS)
            img = _compose_track(frame, cx) if mode == "track" else _compose_fit(frame)
            encoder.stdin.write(img.tobytes())
    finally:
        encoder.stdin.close()
        encoder.wait()
    if encoder.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while encoding {out}")


def reframe_clip(video: Path, start: float, end: float, out: Path, detector: FaceDetector) -> Plan:
    plan = analyze(video, start, end, detector)
    n = len(plan.modes) or 1
    log.info(
        "Framing: %d%% tracked, %d%% blurred-fit, %d cut(s)",
        100 * plan.modes.count("track") // n, 100 * plan.modes.count("fit") // n, len(plan.cuts),
    )
    render_base(video, start, end, plan, out)
    return plan
