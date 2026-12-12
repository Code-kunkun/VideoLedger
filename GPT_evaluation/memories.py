"""Sample JPEG frames from full clips or timestamp windows for GPT."""

import base64
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from videoledger.storage import retry_storage
from videoledger.memory import (
    BASH_MEMORY_FILENAMES, _MEMORY_ROLE_HINTS, _clip_beyond_cutoff,
    _timestamp_to_clip_number, ClipIndex, ClipIndexMMLifelong,
)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

logger = logging.getLogger(__name__)


# ============================================================
# Frame extraction (visual memory payload for GPT-5)
# ============================================================

MAX_IMAGES_PER_QUESTION = 50   # Evaluation budget across all visual calls for one question
DEFAULT_FRAMES_PER_CLIP = 8    # evenly-spaced frames sampled per 30s clip
FRAME_JPEG_QUALITY = 75
FRAME_MAX_SIZE = (512, 512)


def _resize_and_encode_cv2(frame, max_size, jpeg_quality) -> Optional[str]:
    h, w = frame.shape[:2]
    max_h, max_w = max_size
    if h > max_h or w > max_w:
        scale = min(max_h / h, max_w / w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _extract_frames_cv2(video_path: Path, n_frames: int,
                        window: Optional[Tuple[float, float]],
                        max_size, jpeg_quality) -> List[str]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning(f"Cannot open video: {video_path}")
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if total <= 0:
        cap.release()
        return []
    if window is not None and fps > 0:
        lo = max(0, min(total - 1, int(window[0] * fps)))
        hi = max(lo, min(total - 1, int(window[1] * fps)))
    else:
        lo, hi = 0, total - 1
    n = max(1, min(n_frames, hi - lo + 1))
    if n == 1:
        indices = [lo]
    else:
        indices = [lo + int(i * (hi - lo) / (n - 1)) for i in range(n)]
    frames: List[str] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        b64 = _resize_and_encode_cv2(frame, max_size, jpeg_quality)
        if b64:
            frames.append(b64)
    cap.release()
    return frames


def _extract_frames_ffmpeg(video_path: Path, n_frames: int,
                           window: Optional[Tuple[float, float]],
                           max_size, jpeg_quality) -> List[str]:
    with tempfile.TemporaryDirectory(prefix="gpt_vis_") as tmpdir:
        if window is not None:
            lo, hi = window
        else:
            lo = 0.0
            try:
                probe = subprocess.run(
                    ["ffprobe", "-v", "quiet", "-show_entries",
                     "format=duration", "-of", "csv=p=0", str(video_path)],
                    capture_output=True, text=True, timeout=10,
                )
                hi = float(probe.stdout.strip())
            except Exception:
                hi = 30.0
        n = max(1, n_frames)
        if n == 1:
            stamps = [lo]
        else:
            stamps = [lo + i * (hi - lo) / (n - 1) for i in range(n)]
        max_w, max_h = max_size[1], max_size[0]
        scale = (f"scale='min({max_w},iw)':'min({max_h},ih)'"
                 ":force_original_aspect_ratio=decrease")
        frames: List[str] = []
        for i, ts in enumerate(stamps):
            out = os.path.join(tmpdir, f"frame_{i:04d}.jpg")
            try:
                subprocess.run(
                    ["ffmpeg", "-ss", f"{ts:.3f}", "-i", str(video_path),
                     "-vframes", "1", "-vf", scale,
                     "-q:v", str(max(1, min(31, 31 - jpeg_quality * 31 // 100))),
                     "-y", "-loglevel", "error", out],
                    capture_output=True, timeout=15,
                )
                if os.path.exists(out) and os.path.getsize(out) > 0:
                    with open(out, "rb") as f:
                        frames.append(base64.b64encode(f.read()).decode("utf-8"))
            except Exception as e:
                logger.warning(f"ffmpeg frame extraction failed at ts={ts}: {e}")
        return frames


def _extract_frames(video_path: Path, n_frames: int = DEFAULT_FRAMES_PER_CLIP,
                    window: Optional[Tuple[float, float]] = None,
                    max_size: Tuple[int, int] = FRAME_MAX_SIZE,
                    jpeg_quality: int = FRAME_JPEG_QUALITY) -> List[str]:
    """Extract evenly-spaced frames as base64 JPEG strings.

    `window` optionally restricts sampling to [start_sec, end_sec] within
    the clip (used by visual_localize_memory).
    """
    if HAS_CV2:
        frames = _extract_frames_cv2(video_path, n_frames, window,
                                     max_size, jpeg_quality)
        if frames:
            return frames
    return _extract_frames_ffmpeg(video_path, n_frames, window,
                                  max_size, jpeg_quality)


def _frames_arg(args: Dict[str, Any]) -> int:
    v = args.get("max_frames_per_clip")
    if v is None:
        return DEFAULT_FRAMES_PER_CLIP
    try:
        return max(1, min(int(v), 16))
    except Exception:
        return DEFAULT_FRAMES_PER_CLIP


MAX_CLIPS_PER_CALL = 5

_CLIP_DURATION_SEC = 30


@retry_storage
def exec_visual_memory(args: Dict[str, Any], video_dir: Path,
                       video_uid: str,
                       *,
                       image_budget: int = MAX_IMAGES_PER_QUESTION,
                       cutoff_sec: Optional[int] = None) -> Dict[str, Any]:
    """Sample frames from 30s clips. Returns {"text": summary, "images": [b64...]}.

    `image_budget` is the number of images the caller can still inject for
    this question; frame counts are clamped to it.
    cutoff_sec (m3benchrobot): refuse any clip whose 30s-grid end would
    extend past this many seconds into the video — mirrors the text-memory
    rule (an entry is visible only if its END time <= cutoff).
    """
    timestamps = args.get("timestamps", [])
    if not timestamps or not isinstance(timestamps, list):
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS' strings."}

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    clip_dir = video_dir / video_uid
    if not clip_dir.is_dir():
        return {"text": f"Error: Video clips directory not found for {video_uid}"}

    frames_per_clip = min(_frames_arg(args),
                          max(1, image_budget // max(1, len(timestamps))))
    images: List[str] = []
    text_parts: List[str] = []
    clips_loaded = 0

    for ts_str in timestamps:
        if len(images) >= image_budget:
            text_parts.append("[Image budget reached; remaining clips skipped.]")
            break
        clip_num = _timestamp_to_clip_number(ts_str)
        if clip_num is None:
            text_parts.append(f"Could not parse timestamp '{ts_str}'. Expected 'HH:MM:SS'.")
            continue
        if cutoff_sec is not None and (clip_num + 1) * 30 > cutoff_sec:
            text_parts.append(
                f"Clip '{ts_str}': REFUSED — this clip extends past the "
                f"query-time cutoff. Only footage from before the cutoff "
                f"can be watched.")
            continue
        clip_filename = f"{video_uid}_clip_{clip_num:03d}.mp4"
        clip_path = (clip_dir / clip_filename).resolve()
        if not clip_path.is_relative_to(video_dir.resolve()) or not clip_path.is_file():
            text_parts.append(f"Clip not found: {clip_filename} (timestamp '{ts_str}').")
            continue
        n = min(frames_per_clip, image_budget - len(images))
        frames = _extract_frames(clip_path, n_frames=n)
        if not frames:
            text_parts.append(f"Could not extract frames from {clip_filename}.")
            continue
        images.extend(frames)
        clips_loaded += 1
        text_parts.append(f"Clip '{ts_str}' ({clip_filename}): {len(frames)} frames loaded.")

    summary = (f"[Visual Memory] Loaded {len(images)} frames from "
               f"{clips_loaded}/{len(timestamps)} clips.\n" + "\n".join(text_parts))
    return {"text": summary, "images": images}


@retry_storage
def exec_visual_localize_memory(args: Dict[str, Any], video_dir: Path,
                                video_uid: str,
                                *,
                                image_budget: int = MAX_IMAGES_PER_QUESTION,
                                cutoff_sec: Optional[int] = None) -> Dict[str, Any]:
    """Densely sample frames from a SHORT window inside one 30s clip.

    Args:
      timestamp: "HH:MM:SS" — anchors which 30s clip to sample from
                 (clip_NNN where NNN = floor(timestamp_seconds / 30)).
      start_sec / end_sec: window in seconds within the 30s clip.
      reason:    optional free-text rationale for transcript debugging.

    Returns the same shape as exec_visual_memory:
        {"text": <summary>, "images": [b64, ...]}
    """
    ts_str = args.get("timestamp", "")
    if not isinstance(ts_str, str) or not ts_str.strip():
        return {"text": "Error: 'timestamp' must be a non-empty 'HH:MM:SS' string."}
    clip_num = _timestamp_to_clip_number(ts_str)
    if clip_num is None:
        return {"text": f"Error: cannot parse timestamp '{ts_str}'. Expected 'HH:MM:SS'."}

    try:
        start_sec = float(args.get("start_sec"))
        end_sec = float(args.get("end_sec"))
    except (TypeError, ValueError):
        return {"text": "Error: 'start_sec' and 'end_sec' must be numbers."}
    if not (0 <= start_sec < _CLIP_DURATION_SEC):
        return {"text": (f"Error: 'start_sec' must be in [0, {_CLIP_DURATION_SEC}); "
                         f"got {start_sec}.")}
    if not (start_sec < end_sec <= _CLIP_DURATION_SEC):
        return {"text": (f"Error: 'end_sec' must be in (start_sec, {_CLIP_DURATION_SEC}]; "
                         f"got start_sec={start_sec}, end_sec={end_sec}.")}

    # Cutoff on the sub-window's absolute end within the video (m3benchrobot).
    if cutoff_sec is not None and clip_num * 30 + end_sec > cutoff_sec:
        return {"text": (
            f"Error: window '{ts_str}' [+{start_sec:g}s, +{end_sec:g}s] "
            f"REFUSED — it extends past the query-time cutoff. Choose an "
            f"earlier window or an earlier clip.")}

    clip_dir = video_dir / video_uid
    clip_filename = f"{video_uid}_clip_{clip_num:03d}.mp4"
    clip_path = (clip_dir / clip_filename).resolve()
    if not clip_path.is_relative_to(video_dir.resolve()) or not clip_path.is_file():
        return {"text": (f"Error: parent clip not found: {clip_filename} "
                         f"(timestamp '{ts_str}' resolved to clip #{clip_num}).")}

    n = min(_frames_arg(args), image_budget)
    frames = _extract_frames(clip_path, n_frames=n, window=(start_sec, end_sec))
    if not frames:
        return {"text": f"Error: could not extract frames from {clip_filename} window."}

    summary_lines = [
        f"[Visual Localize Memory] Sampled {len(frames)} frames from "
        f"{clip_filename} window [{start_sec:g}s, {end_sec:g}s].",
        f"  parent: {clip_filename}  (anchor timestamp '{ts_str}')",
    ]
    reason = args.get("reason") or ""
    if reason:
        summary_lines.append(f"  reason: {reason}")
    return {"text": "\n".join(summary_lines), "images": frames}


@retry_storage
def exec_visual_memory_egolife(args: Dict[str, Any],
                                clip_index: 'ClipIndex',
                                *,
                                image_budget: int = MAX_IMAGES_PER_QUESTION,
                                cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """
    EgoLife visual memory: lookup clips by day + timestamps, sample frames.
    Returns {"text": summary, "images": [b64, ...]}
    """
    day = args.get("day", "")
    if not day or not isinstance(day, str):
        return {"text": "Error: 'day' must be a string like 'DAY1'."}

    timestamps = args.get("timestamps", [])
    if not timestamps or not isinstance(timestamps, list):
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS'."}

    day_upper = day.upper().strip()
    if not day_upper.startswith("DAY"):
        day_upper = "DAY" + day_upper

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    frames_per_clip = min(_frames_arg(args),
                          max(1, image_budget // max(1, len(timestamps))))
    images: List[str] = []
    text_parts: List[str] = []
    clips_loaded = 0
    day_num = int(re.sub(r"\D", "", day_upper) or 0)

    for ts_str in timestamps:
        if len(images) >= image_budget:
            text_parts.append("[Image budget reached; remaining clips skipped.]")
            break
        ts_str = ts_str.strip()
        m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})", ts_str)
        if not m:
            text_parts.append(f"Could not parse timestamp '{ts_str}'. Expected 'HH:MM:SS'.")
            continue
        hh, mm, ss = m.group(1).zfill(2), m.group(2), m.group(3)

        start_sec = int(hh) * 3600 + int(mm) * 60 + int(ss)
        # Judge against the clip's ACTUAL end when the index knows it —
        # most EgoLife clips are shorter than 30s, and assuming 30s would
        # refuse clips whose caption the filtered text memory still shows.
        clip_end = clip_index.end_sec_by_hms(day_upper, hh, mm, ss)
        if _clip_beyond_cutoff(day_num, start_sec, cutoff_int,
                               end_sec=clip_end):
            text_parts.append(
                f"Clip {day_upper} {ts_str}: REFUSED — this clip extends "
                f"past the query-time cutoff. Only footage from before the "
                f"cutoff can be watched.")
            continue

        clip_path = clip_index.lookup_by_hms(day_upper, hh, mm, ss)
        if clip_path is None:
            text_parts.append(f"No clip found for {day_upper} {ts_str} in index.")
            continue
        if not clip_path.is_file():
            text_parts.append(f"Clip file not found: {clip_path.name}")
            continue

        n = min(frames_per_clip, image_budget - len(images))
        frames = _extract_frames(clip_path, n_frames=n)
        if not frames:
            text_parts.append(f"Could not extract frames from {clip_path.name}.")
            continue
        images.extend(frames)
        clips_loaded += 1
        text_parts.append(
            f"Clip {day_upper} {ts_str} ({clip_path.name}): {len(frames)} frames loaded.")

    summary = (
        f"[Visual Memory] Loaded {len(images)} frames from "
        f"{clips_loaded}/{len(timestamps)} clips.\n" + "\n".join(text_parts)
    )
    return {"text": summary, "images": images}


@retry_storage
def exec_visual_localize_memory_egolife(
        args: Dict[str, Any],
        clip_index: 'ClipIndex',
        *,
        image_budget: int = MAX_IMAGES_PER_QUESTION,
        cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """EgoLife variant of visual_localize_memory: densely sample frames from
    a window inside one clip located via the (day, timestamp) ClipIndex.

    The query-time cutoff is enforced on the sub-window's absolute END
    (anchor + end_sec), so unlike whole-clip visual_memory this can still
    serve the pre-cutoff part of a clip that straddles the cutoff.
    """
    day = args.get("day", "")
    if not day or not isinstance(day, str):
        return {"text": "Error: 'day' must be a string like 'DAY1'."}
    day_upper = day.upper().strip()
    if not day_upper.startswith("DAY"):
        day_upper = "DAY" + day_upper

    ts_str = str(args.get("timestamp", "")).strip()
    m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})", ts_str)
    if not m:
        return {"text": (f"Error: cannot parse timestamp '{ts_str}'. "
                         "Expected 'HH:MM:SS'.")}

    try:
        start_sec = float(args.get("start_sec"))
        end_sec = float(args.get("end_sec"))
    except (TypeError, ValueError):
        return {"text": "Error: 'start_sec' and 'end_sec' must be numbers."}
    if not (0 <= start_sec < _CLIP_DURATION_SEC):
        return {"text": (f"Error: 'start_sec' must be in [0, {_CLIP_DURATION_SEC}); "
                         f"got {start_sec}.")}
    if not (start_sec < end_sec <= _CLIP_DURATION_SEC):
        return {"text": (f"Error: 'end_sec' must be in (start_sec, {_CLIP_DURATION_SEC}]; "
                         f"got start_sec={start_sec}, end_sec={end_sec}.")}

    hh, mm, ss = m.group(1).zfill(2), m.group(2), m.group(3)
    day_num = int(re.sub(r"\D", "", day_upper) or 0)
    anchor_sec = int(hh) * 3600 + int(mm) * 60 + int(ss)

    # Cutoff on the sub-window's absolute end (anchor + end_sec), clamped to
    # the parent clip's actual end when the index knows it — frames cannot be
    # sampled past the file's real end, so a window that nominally overshoots
    # a short clip must not be refused for the overshoot.
    sub_abs_end = anchor_sec + end_sec
    actual_end = clip_index.end_sec_by_hms(day_upper, hh, mm, ss)
    if actual_end is not None:
        sub_abs_end = min(sub_abs_end, actual_end)
    if _clip_beyond_cutoff(day_num, anchor_sec, cutoff_int,
                           end_sec=sub_abs_end):
        return {"text": (
            f"Error: sub-window {day_upper} {ts_str} [+{start_sec:g}s, +{end_sec:g}s] "
            f"REFUSED — it extends past the query-time cutoff. Choose an "
            f"earlier window or an earlier clip.")}

    clip_path = clip_index.lookup_by_hms(day_upper, hh, mm, ss)
    if clip_path is None:
        return {"text": (f"Error: no clip found for {day_upper} {ts_str} in the "
                         "index. Use a clip START timestamp exactly as it "
                         "appears in the text memories.")}
    if not clip_path.is_file():
        return {"text": f"Error: clip file not found: {clip_path.name}"}

    n = min(_frames_arg(args), image_budget)
    frames = _extract_frames(clip_path, n_frames=n, window=(start_sec, end_sec))
    if not frames:
        return {"text": f"Error: could not extract frames from {clip_path.name} window."}

    summary_lines = [
        f"[Visual Localize Memory] Sampled {len(frames)} frames from "
        f"{clip_path.name} window [{start_sec:g}s, {end_sec:g}s].",
        f"  parent: {clip_path.name}  ({day_upper} anchor '{ts_str}')",
    ]
    reason = args.get("reason") or ""
    if reason:
        summary_lines.append(f"  reason: {reason}")
    return {"text": "\n".join(summary_lines), "images": frames}


@retry_storage
def exec_visual_memory_mmlifelong(args: Dict[str, Any],
                                   clip_index: 'ClipIndexMMLifelong',
                                   *,
                                   image_budget: int = MAX_IMAGES_PER_QUESTION,
                                   cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """
    MM-Lifelong visual memory: lookup clips by 'Day N' + timestamps, sample
    frames. Returns {"text": summary, "images": [b64, ...]}
    """
    day = args.get("day", "")
    if not day or not isinstance(day, str):
        return {"text": "Error: 'day' must be a string like 'Day 4' or 'Day 11'."}

    timestamps = args.get("timestamps", [])
    if not timestamps or not isinstance(timestamps, list):
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS'."}

    day_m = re.search(r"(\d+)", day)
    if not day_m:
        return {"text": f"Error: cannot parse day number from '{day}'. Expected 'Day 4', 'Day 11', etc."}
    day_num = int(day_m.group(1))

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    frames_per_clip = min(_frames_arg(args),
                          max(1, image_budget // max(1, len(timestamps))))
    images: List[str] = []
    text_parts: List[str] = []
    clips_loaded = 0

    for ts_str in timestamps:
        if len(images) >= image_budget:
            text_parts.append("[Image budget reached; remaining clips skipped.]")
            break
        ts_str = ts_str.strip()
        m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})", ts_str)
        if not m:
            text_parts.append(f"Could not parse timestamp '{ts_str}'. Expected 'HH:MM:SS'.")
            continue
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))

        start_sec = hh * 3600 + mm * 60 + ss
        if _clip_beyond_cutoff(day_num, start_sec, cutoff_int):
            text_parts.append(
                f"Clip Day {day_num} {ts_str}: REFUSED — this 30s clip "
                f"extends past the query-time cutoff. Only footage from "
                f"before the cutoff can be watched.")
            continue

        clip_path = clip_index.lookup(day_num, hh, mm, ss)
        if clip_path is None:
            text_parts.append(f"No clip found for Day {day_num} {ts_str}.")
            continue
        if not clip_path.is_file():
            text_parts.append(f"Clip file not found: {clip_path.name}")
            continue

        n = min(frames_per_clip, image_budget - len(images))
        frames = _extract_frames(clip_path, n_frames=n)
        if not frames:
            text_parts.append(f"Could not extract frames from {clip_path.name}.")
            continue
        images.extend(frames)
        clips_loaded += 1
        text_parts.append(
            f"Clip Day {day_num} {ts_str} ({clip_path.name}): {len(frames)} frames loaded.")

    summary = (
        f"[Visual Memory] Loaded {len(images)} frames from "
        f"{clips_loaded}/{len(timestamps)} clips.\n" + "\n".join(text_parts)
    )
    return {"text": summary, "images": images}


def build_tools_bash_multimem(memories: List[str],
                              has_visual: bool = False,
                              has_localize: bool = False,
                              visual_style: str = "timestamps") -> List[Dict[str, Any]]:
    """OpenAI-format tool schemas for run_eval_all.py (bash-multi-memory).

    `bash` + `read` operate inside the per-question working directory, where
    each enabled memory is exposed as a fixed filename (caption_memory.md,
    audio_memory.md, ocr_memory.md). `visual_style` picks the visual_memory
    schema:
      - "timestamps":  clip lookup by 'HH:MM:SS' (standard video benchmarks);
                       visual_localize_memory available when has_localize.
      - "egolife":     lookup by day ('DAY1') + timestamps.
      - "mmlifelong":  lookup by day ('Day 4') + timestamps.
    """
    file_hints = "; ".join(
        f"{BASH_MEMORY_FILENAMES.get(m, m + '_memory.md')} = "
        f"{_MEMORY_ROLE_HINTS.get(m, m)}"
        for m in memories
    )
    tools: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": (
                    "Execute a bash command in the per-question working "
                    f"directory. Available memory files: {file_hints}. "
                    "Use grep/awk/sed/head/tail/wc/sort/uniq and pipes. "
                    "Do NOT use find/locate/python/curl/ffmpeg. The directory "
                    "is READ-ONLY — do not write files, and do not call bash "
                    "just to echo a note. To read a file with pagination, use "
                    "the separate `read` TOOL — `read` is NOT a shell command "
                    "here."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string",
                                    "description": "Bash command to execute"},
                        "timeout": {"type": "number",
                                    "description": "Timeout in seconds (optional)"},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": (
                    "Read a text file in the working directory with "
                    f"pagination. Use offset/limit for large files. Memory "
                    f"files: {file_hints}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string",
                                 "description": "File path (relative to the working directory)"},
                        "offset": {"type": "number",
                                   "description": "Start line (1-indexed, default 1)"},
                        "limit": {"type": "number",
                                  "description": "Max lines to read (default: to end)"},
                    },
                    "required": ["path"],
                },
            },
        },
    ]

    _frames_prop = {
        "type": "integer",
        "description": (f"Max frames to sample per clip (default "
                        f"{DEFAULT_FRAMES_PER_CLIP}, cap 16). Total is capped "
                        f"at {MAX_IMAGES_PER_QUESTION} images per question."),
    }

    if has_visual and visual_style == "timestamps":
        tools.append({
            "type": "function",
            "function": {
                "name": "visual_memory",
                "description": (
                    "Retrieve VIDEO FRAMES sampled from specific 30-second "
                    "segments. Use when you need to SEE what happened "
                    "(objects, colors, spatial relationships, on-screen "
                    "detail). First locate relevant timestamps via the text "
                    "memories, then call this. Timestamps format: 'HH:MM:SS'. "
                    f"Max {MAX_CLIPS_PER_CALL} clips per call, "
                    f"{MAX_IMAGES_PER_QUESTION} images total per question."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timestamps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of clip start timestamps, e.g. ['00:01:30', '00:05:00']",
                        },
                        "max_frames_per_clip": _frames_prop,
                    },
                    "required": ["timestamps"],
                },
            },
        })
        if has_localize:
            tools.append({
                "type": "function",
                "function": {
                    "name": "visual_localize_memory",
                    "description": (
                        "Zoom in to a SHORT SUB-WINDOW inside one 30-second "
                        "clip and sample frames densely from it. Use this "
                        "AFTER visual_memory has shown a clip but you need "
                        "higher temporal precision (e.g. seconds 12-18). The "
                        "30s clip is identified by `timestamp` (HH:MM:SS); "
                        "the window by `start_sec`/`end_sec` WITHIN that "
                        "clip. Counts toward the same per-question image "
                        "budget as visual_memory."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "timestamp": {
                                "type": "string",
                                "description": (
                                    "Anchor timestamp in HH:MM:SS — any timestamp inside "
                                    "the desired 30s clip works (clip number is floor(seconds/30))."
                                ),
                            },
                            "start_sec": {"type": "number",
                                          "description": "Window start, seconds within the 30s clip. 0 <= start_sec < 30."},
                            "end_sec": {"type": "number",
                                        "description": "Window end, seconds within the 30s clip. start_sec < end_sec <= 30."},
                            "max_frames_per_clip": _frames_prop,
                            "reason": {"type": "string",
                                       "description": "Optional one-line rationale for this window."},
                        },
                        "required": ["timestamp", "start_sec", "end_sec"],
                    },
                },
            })
    elif has_visual and visual_style == "egolife":
        tools.append({
            "type": "function",
            "function": {
                "name": "visual_memory",
                "description": (
                    "Retrieve VIDEO FRAMES sampled from specific 30-second "
                    "segments. Use when you need to SEE what happened "
                    "(objects, text, visual details). First locate relevant "
                    "timestamps via the text memories, then call this. "
                    "Provide the day (e.g. 'DAY1') and timestamps "
                    f"(e.g. ['11:09:43']). Max {MAX_CLIPS_PER_CALL} clips per "
                    f"call, {MAX_IMAGES_PER_QUESTION} images total per question."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "day": {"type": "string",
                                "description": "Day label, e.g. 'DAY1', 'DAY3'"},
                        "timestamps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of clip start timestamps, e.g. ['11:09:43', '12:05:00']",
                        },
                        "max_frames_per_clip": _frames_prop,
                    },
                    "required": ["day", "timestamps"],
                },
            },
        })
        if has_localize:
            tools.append({
                "type": "function",
                "function": {
                    "name": "visual_localize_memory",
                    "description": (
                        "Zoom in to a SHORT SUB-WINDOW inside one ~30-second "
                        "clip and sample frames densely from it. The clip is "
                        "identified by `day` + `timestamp` — the timestamp "
                        "must be a clip START time exactly as it appears in "
                        "the text memories. The window is given by "
                        "`start_sec`/`end_sec` WITHIN that clip. Counts "
                        "toward the same per-question image budget."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "day": {"type": "string",
                                    "description": "Day label, e.g. 'DAY1', 'DAY3'"},
                            "timestamp": {
                                "type": "string",
                                "description": (
                                    "Anchor clip START timestamp in HH:MM:SS, exactly as "
                                    "shown in the text memories (e.g. '11:09:43')."
                                ),
                            },
                            "start_sec": {"type": "number",
                                          "description": "Window start, seconds within the clip. 0 <= start_sec < 30."},
                            "end_sec": {"type": "number",
                                        "description": "Window end, seconds within the clip. start_sec < end_sec <= 30."},
                            "max_frames_per_clip": _frames_prop,
                            "reason": {"type": "string",
                                       "description": "Optional one-line rationale for this window."},
                        },
                        "required": ["day", "timestamp", "start_sec", "end_sec"],
                    },
                },
            })
    elif has_visual and visual_style == "mmlifelong":
        tools.append({
            "type": "function",
            "function": {
                "name": "visual_memory",
                "description": (
                    "Retrieve VIDEO FRAMES sampled from specific 30-second "
                    "segments. Use when you need to SEE what happened "
                    "(objects, text, visual details). First locate relevant "
                    "timestamps via the text memories, then call this. "
                    "Provide the day (e.g. 'Day 4', 'Day 11') and timestamps "
                    f"(e.g. ['00:02:30']). Max {MAX_CLIPS_PER_CALL} clips per "
                    f"call, {MAX_IMAGES_PER_QUESTION} images total per question."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "day": {"type": "string",
                                "description": "Day label, e.g. 'Day 4', 'Day 11', 'Day 18'"},
                        "timestamps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of clip start timestamps, e.g. ['00:02:30', '01:05:00']",
                        },
                        "max_frames_per_clip": _frames_prop,
                    },
                    "required": ["day", "timestamps"],
                },
            },
        })

    return tools
