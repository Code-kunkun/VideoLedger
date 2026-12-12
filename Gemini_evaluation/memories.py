#!/usr/bin/env python3
"""
Memory system implementations — tool declarations and executors.

Supports:
  - Caption Memory (bash + read tools)
  - Visual Memory (video clip retrieval)
  - OCR Memory (text from video frames)
  - Audio Memory (speech/subtitle transcriptions)
"""

import os
import re
import base64
import hashlib
import logging
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google.genai import types

from videoledger.storage import raise_if_transient, retry_storage
from videoledger.memory import (
    BASH_MEMORY_FILENAMES,
    build_memory_shell,
    check_memory_shell,
    exec_bash,
    exec_read,
    _timestamp_to_clip_number,
    _clip_beyond_cutoff,
    ClipIndex,
    ClipIndexMMLifelong,
    _MEMORY_ROLE_HINTS,
    infer_memory_from_bash_command,
)

__all__ = [
    "BASH_MEMORY_FILENAMES", "ClipIndex", "ClipIndexMMLifelong", "MAX_CLIPS_PER_CALL",
    "MAX_TOTAL_VIDEOS", "build_memory_shell", "build_tools_bash_multimem",
    "check_memory_shell", "exec_bash", "exec_read", "exec_visual_localize_memory",
    "exec_visual_localize_memory_egolife", "exec_visual_memory", "exec_visual_memory_egolife",
    "exec_visual_memory_mmlifelong", "infer_memory_from_bash_command",
]

_dslog = logging.getLogger(__name__ + ".downscale")


# ============================================================
# Downscale clips with FFmpeg when a request approaches its video byte budget.
# ============================================================
#
# Tunables via environment (all optional):
#   GEMINI_VIDEO_DOWNSCALE_CACHE_DIR    : cache root, default
#                                         ~/.cache/videoledger/clips
#   GEMINI_VIDEO_DOWNSCALE_MAX_WIDTH    : max width in px, default 1280
#                                         (16:9 sources land at 1280x720)
#   GEMINI_VIDEO_DOWNSCALE_CRF          : x264 CRF, default 30
#   GEMINI_VIDEO_DOWNSCALE_PRESET       : x264 preset, default veryfast
#   GEMINI_VIDEO_DOWNSCALE_AUDIO_BITRATE: aac bitrate, default 32k
#   GEMINI_VIDEO_SINGLE_CLIP_MAX_MB     : per-clip size threshold, default 20.
#                                         Any single clip larger than this is
#                                         downscaled even when the caller's
#                                         cumulative payload budget hasn't been
#                                         reached yet. Set <= 0 to disable.
#
# The DECISION of when to downscale (per-turn / per-run budget) lives in the
# eval scripts — this module unconditionally downscales when force_downscale
# is True. The single-clip threshold is the one exception: it is enforced
# here, at the load funnel, because it is a property of the clip itself.

_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "videoledger" / "clips"
_DEFAULT_MAX_WIDTH = 1280
_DEFAULT_CRF = 30
_DEFAULT_PRESET = "veryfast"
_DEFAULT_AUDIO_BR = "32k"
_DEFAULT_SINGLE_CLIP_MAX_MB = 20.0

_DOWNSCALE_LOCKS: Dict[str, threading.Lock] = {}
_DOWNSCALE_LOCKS_GUARD = threading.Lock()


def _downscale_params() -> Dict[str, Any]:
    def _f(v, default):
        return v if (v is not None and v != "") else default
    return {
        "cache_dir": Path(_f(os.environ.get("GEMINI_VIDEO_DOWNSCALE_CACHE_DIR"),
                              _DEFAULT_CACHE_DIR)),
        "max_width": int(_f(os.environ.get("GEMINI_VIDEO_DOWNSCALE_MAX_WIDTH"),
                             _DEFAULT_MAX_WIDTH)),
        "crf": int(_f(os.environ.get("GEMINI_VIDEO_DOWNSCALE_CRF"),
                       _DEFAULT_CRF)),
        "preset": _f(os.environ.get("GEMINI_VIDEO_DOWNSCALE_PRESET"),
                      _DEFAULT_PRESET),
        "audio_br": _f(os.environ.get("GEMINI_VIDEO_DOWNSCALE_AUDIO_BITRATE"),
                        _DEFAULT_AUDIO_BR),
    }


def _cache_key(src: Path, params: Dict[str, Any]) -> str:
    try:
        mtime = int(src.stat().st_mtime)
    except OSError as e:
        raise_if_transient(e)
        mtime = 0
    ident = "|".join([
        str(src.resolve()),
        str(mtime),
        f"w{params['max_width']}",
        f"crf{params['crf']}",
        f"p{params['preset']}",
        f"ab{params['audio_br']}",
    ])
    return hashlib.sha1(ident.encode()).hexdigest()


def _lock_for(src: Path) -> threading.Lock:
    key = str(src.resolve())
    with _DOWNSCALE_LOCKS_GUARD:
        lock = _DOWNSCALE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DOWNSCALE_LOCKS[key] = lock
        return lock


def _ffmpeg_transcode(src: Path, dst: Path, params: Dict[str, Any]) -> bool:
    if shutil.which("ffmpeg") is None:
        _dslog.warning("ffmpeg not on PATH; cannot downscale %s", src)
        return False
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    scale = f"scale='min(iw,{params['max_width']}):-2'"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-vf", scale,
        "-c:v", "libx264",
        "-preset", params["preset"],
        "-crf", str(params["crf"]),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", params["audio_br"],
        "-movflags", "+faststart",
        "-f", "mp4",     # `.part` suffix confuses ffmpeg's demuxer auto-detect
        str(tmp),
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=300)
    except subprocess.TimeoutExpired:
        _dslog.warning("ffmpeg timed out downscaling %s", src)
        tmp.unlink(missing_ok=True)
        return False
    except Exception as e:
        raise_if_transient(e)
        _dslog.warning("ffmpeg failed to start (%s): %s", src, e)
        tmp.unlink(missing_ok=True)
        return False
    if proc.returncode != 0:
        _dslog.warning("ffmpeg rc=%s for %s\nstderr: %s",
                       proc.returncode, src,
                       proc.stderr.decode("utf-8", errors="replace")[:400])
        tmp.unlink(missing_ok=True)
        return False
    try:
        tmp.replace(dst)
    except OSError as e:
        raise_if_transient(e)
        _dslog.warning("cache rename failed for %s: %s", src, e)
        tmp.unlink(missing_ok=True)
        return False
    return True


def _downscale_clip(clip_path: Path) -> Tuple[Optional[Path], Optional[str]]:
    """Force ffmpeg downscale. Returns (cache_path, note) or (None, err_note).
    Cached by (abs path, mtime, ffmpeg args). Concurrent same-source calls
    are serialized so only one ffmpeg runs.
    """
    params = _downscale_params()
    try:
        src_size = clip_path.stat().st_size
    except OSError as e:
        raise_if_transient(e)
        return None, f"stat failed: {type(e).__name__}"
    cache_dir = params["cache_dir"]
    cache_path = cache_dir / (_cache_key(clip_path, params) + ".mp4")
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path, (
            f"downscaled {src_size/1e6:.1f}MB -> "
            f"{cache_path.stat().st_size/1e6:.1f}MB (cached)"
        )
    with _lock_for(clip_path):
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path, (
                f"downscaled {src_size/1e6:.1f}MB -> "
                f"{cache_path.stat().st_size/1e6:.1f}MB (cached)"
            )
        ok = _ffmpeg_transcode(clip_path, cache_path, params)
        if ok:
            new_size = cache_path.stat().st_size
            _dslog.info("downscaled %s: %.1fMB -> %.1fMB",
                        clip_path.name, src_size/1e6, new_size/1e6)
            return cache_path, (
                f"downscaled {src_size/1e6:.1f}MB -> {new_size/1e6:.1f}MB"
            )
    return None, (
        f"ffmpeg downscale failed; source is {src_size/1e6:.1f}MB"
    )


def _single_clip_max_bytes() -> Optional[Tuple[int, float]]:
    """Per-clip size threshold as (bytes, configured_mb), or None when
    disabled (<= 0)."""
    raw = os.environ.get("GEMINI_VIDEO_SINGLE_CLIP_MAX_MB")
    try:
        mb = float(raw) if raw not in (None, "") else _DEFAULT_SINGLE_CLIP_MAX_MB
    except ValueError:
        mb = _DEFAULT_SINGLE_CLIP_MAX_MB
    return (int(mb * 1024 * 1024), mb) if mb > 0 else None


def _load_clip_b64(clip_path: Path,
                   *,
                   force_downscale: bool = False,
                   ) -> Tuple[Optional[str], Optional[str], int]:
    """Read a clip as base64.

    force_downscale=False (default): read source as-is — UNLESS the single
    clip itself exceeds GEMINI_VIDEO_SINGLE_CLIP_MAX_MB (default 20), in
    which case it is downscaled anyway.
    force_downscale=True: transcode via ffmpeg cache, read the smaller mp4.

    Returns (b64, note, raw_bytes_read):
      * raw_bytes_read is len(bytes read from disk) — caller adds this to the
        cumulative payload counter. Base64 inflates ~33%, so the SENT payload
        is ~len(b64) = raw_bytes_read * 4 / 3.
      * b64 is None if we couldn't get the clip in some form; note explains.
    """
    ds_reason: Optional[str] = None
    if force_downscale:
        ds_reason = "payload budget"
    else:
        threshold = _single_clip_max_bytes()
        if threshold is not None:
            max_bytes, max_mb = threshold
            try:
                src_size = clip_path.stat().st_size
            except OSError as e:
                raise_if_transient(e)
                src_size = 0
            if src_size > max_bytes:
                force_downscale = True
                ds_reason = (f"single clip {src_size/1e6:.1f}MB > "
                             f"{max_mb:g}MB threshold")

    src_to_read = clip_path
    note: Optional[str] = None
    if force_downscale:
        smaller, ds_note = _downscale_clip(clip_path)
        if smaller is not None:
            src_to_read = smaller
            note = f"{ds_note} ({ds_reason})" if ds_reason else ds_note
        else:
            # Retain the original clip when transcoding is unavailable.
            note = ds_note
    try:
        with open(src_to_read, "rb") as f:
            raw = f.read()
        return base64.b64encode(raw).decode("utf-8"), note, len(raw)
    except Exception as e:
        raise_if_transient(e)
        return None, f"read failed for {src_to_read.name}: {type(e).__name__}", 0


def _budget_forces_downscale(clip_path: Path, loaded_bytes: int,
                             payload_remaining: Optional[int]) -> bool:
    """Pre-emptive payload check: would reading this clip at its on-disk
    size push the caller's cumulative payload past its budget?

    Include bytes already loaded in this call when deciding whether its
    next clip needs downscaling.
    """
    if payload_remaining is None:
        return False
    try:
        size = clip_path.stat().st_size
    except OSError as e:
        raise_if_transient(e)
        return False
    return loaded_bytes + size > payload_remaining

# ============================================================
# Constants
# ============================================================

MAX_CLIPS_PER_CALL = 5
MAX_TOTAL_VIDEOS = 10  # Gemini limit on video parts per request

@retry_storage
def exec_visual_memory(args: Dict[str, Any], video_dir: Path,
                       video_uid: str,
                       *,
                       force_downscale: bool = False,
                       payload_remaining: Optional[int] = None,
                       cutoff_sec: Optional[int] = None) -> Dict[str, Any]:
    """Load video clips. Returns {"text": summary, "videos": [...]}.

    Each videos entry: {"b64", "filename", "raw_bytes"}. Caller can use
    raw_bytes to update a per-request cumulative payload counter.
    Pass force_downscale=True to route through the ffmpeg downscale cache
    when the cumulative payload is near the configured byte budget.
    payload_remaining (bytes) enables the pre-emptive per-clip check: any
    clip whose on-disk size would push this call past the remaining budget
    is downscaled even when force_downscale=False.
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

    videos = []
    text_parts = []
    loaded_bytes = 0

    for ts_str in timestamps:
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
        clip_path = clip_dir / clip_filename

        if not clip_path.exists():
            text_parts.append(f"Clip not found: {clip_filename} (timestamp '{ts_str}').")
            continue

        try:
            clip_force = force_downscale or _budget_forces_downscale(
                clip_path, loaded_bytes, payload_remaining)
            b64, note, raw_bytes = _load_clip_b64(clip_path,
                                                  force_downscale=clip_force)
            if b64 is None:
                text_parts.append(
                    f"Clip '{ts_str}' ({clip_filename}): NOT injected — {note}")
                continue
            loaded_bytes += raw_bytes
            videos.append({"b64": b64, "filename": clip_filename,
                           "raw_bytes": raw_bytes})
            suffix = f" [{note}]" if note else ""
            text_parts.append(f"Clip '{ts_str}' ({clip_filename}): loaded.{suffix}")
        except Exception as e:
            raise_if_transient(e)
            text_parts.append(f"Error reading {clip_filename}: {type(e).__name__}")

    summary = f"[Visual Memory] Loaded {len(videos)}/{len(timestamps)} clips.\n" + "\n".join(text_parts)
    return {"text": summary, "videos": videos}


# ============================================================
# Fine-grained visual memory: cut a sub-clip out of a 30s clip
# ============================================================

# Where the 30s clip boundary sits, in seconds.
_CLIP_DURATION_SEC = 30


def _ffmpeg_cut(src: Path, dst: Path, start_sec: float, duration_sec: float) -> Tuple[bool, str]:
    """Stream-copy a sub-segment of `src` into `dst`.

    Uses `-c copy` (no re-encoding) and `-an` (no audio) — sub-second cuts
    snap back to the nearest keyframe at or before `start_sec`, so the actual
    output may begin up to one GOP (~1-2s) earlier than requested. For
    long-video QA where the model is reasoning over multi-second windows,
    that approximation is fine and the speedup over libx264 re-encode is
    ~30-50x per call. Audio is dropped because audio_memory already covers
    speech/dialogue at higher fidelity.
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(src),
        "-t", f"{duration_sec:.3f}",
        "-c", "copy",
        "-an",
        "-avoid_negative_ts", "make_zero",
        "-loglevel", "error",
        str(dst),
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if proc.returncode != 0:
            return False, f"ffmpeg exited with code {proc.returncode}"
        if not dst.exists() or dst.stat().st_size == 0:
            return False, "ffmpeg produced an empty file"
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timed out after 30s"
    except FileNotFoundError:
        return False, "ffmpeg not found on PATH"
    except Exception as e:
        raise_if_transient(e)
        return False, type(e).__name__


@retry_storage
def exec_visual_localize_memory(args: Dict[str, Any], video_dir: Path,
                                video_uid: str,
                                *,
                                force_downscale: bool = False,
                                payload_remaining: Optional[int] = None,
                                cutoff_sec: Optional[int] = None) -> Dict[str, Any]:
    """Cut a sub-segment from a 30s clip and return it as base64.

    Args:
      timestamp: "HH:MM:SS" — anchors which 30s clip to cut from
                 (clip_NNN where NNN = floor(timestamp_seconds / 30)).
      start_sec: seconds offset within the 30s clip, 0 <= start_sec < 30.
      end_sec:   seconds offset within the 30s clip, start_sec < end_sec <= 30.
      reason:    optional free-text rationale for transcript debugging.

    Returns the same shape as exec_visual_memory:
        {"text": <summary>, "videos": [{"b64": ..., "filename": ...}]}
    """
    ts_str = args.get("timestamp", "")
    if not isinstance(ts_str, str) or not ts_str.strip():
        return {"text": "Error: 'timestamp' must be a non-empty 'HH:MM:SS' string."}

    clip_num = _timestamp_to_clip_number(ts_str)
    if clip_num is None:
        return {"text": f"Error: cannot parse timestamp '{ts_str}'. Expected 'HH:MM:SS'."}

    # Validate sub-second window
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

    duration = end_sec - start_sec

    # Cutoff on the sub-clip's absolute end within the video (m3benchrobot).
    if cutoff_sec is not None and clip_num * 30 + end_sec > cutoff_sec:
        return {"text": (
            f"Error: sub-clip '{ts_str}' [+{start_sec:g}s, +{end_sec:g}s] "
            f"REFUSED — it extends past the query-time cutoff. Choose an "
            f"earlier window or an earlier clip.")}

    # Locate the parent 30s clip
    clip_dir = video_dir / video_uid
    clip_filename = f"{video_uid}_clip_{clip_num:03d}.mp4"
    clip_path = clip_dir / clip_filename
    if not clip_path.exists():
        return {"text": (f"Error: parent clip not found: {clip_filename} "
                         f"(timestamp '{ts_str}' resolved to clip #{clip_num}).")}

    reason = args.get("reason") or ""

    # Cut into a temp dir so concurrent calls do not clobber each other.
    with tempfile.TemporaryDirectory(prefix="vis_localize_") as tmpdir:
        sub_name = f"{video_uid}_clip_{clip_num:03d}_{start_sec:g}-{end_sec:g}.mp4"
        sub_path = Path(tmpdir) / sub_name
        ok, err = _ffmpeg_cut(clip_path, sub_path, start_sec, duration)
        if not ok:
            return {"text": (f"Error: ffmpeg failed cutting "
                             f"{clip_filename}[{start_sec}s-{end_sec}s]: {err}")}
        try:
            sub_force = force_downscale or _budget_forces_downscale(
                sub_path, 0, payload_remaining)
            video_b64, note, raw_bytes = _load_clip_b64(
                sub_path, force_downscale=sub_force)
            if video_b64 is None:
                return {"text": f"Error: sub-clip {sub_name} not injectable — {note}"}
        except Exception as e:
            raise_if_transient(e)
            return {"text": f"Error reading sub-clip {sub_name}: {type(e).__name__}"}

    summary_lines = [
        f"[Visual Localize Memory] Cut 1 sub-clip "
        f"({duration:g}s) from {clip_filename}.",
        f"  parent: {clip_filename}  (anchor timestamp '{ts_str}')",
        f"  window: [{start_sec:g}s, {end_sec:g}s] within the 30s clip",
    ]
    if reason:
        summary_lines.append(f"  reason: {reason}")
    if note:
        summary_lines.append(f"  note:   {note}")

    return {
        "text": "\n".join(summary_lines),
        "videos": [{"b64": video_b64, "filename": sub_name,
                    "raw_bytes": raw_bytes}],
    }

# ============================================================
# EgoLife clip index (maps (day, start_time_hhmmss) -> video_path)
# ============================================================


@retry_storage
def exec_visual_memory_egolife(args: Dict[str, Any],
                                clip_index: 'ClipIndex',
                                *,
                                force_downscale: bool = False,
                                payload_remaining: Optional[int] = None,
                                cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """
    EgoLife visual memory: lookup clips by day + timestamps.
    Returns {"text": summary, "videos": [{"b64": ..., "filename": ...}]}
    """
    day = args.get("day", "")
    if not day or not isinstance(day, str):
        return {"text": "Error: 'day' must be a string like 'DAY1'."}

    timestamps = args.get("timestamps", [])
    if not timestamps or not isinstance(timestamps, list):
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS'."}

    # Normalize day
    day_upper = day.upper().strip()
    if not day_upper.startswith("DAY"):
        day_upper = "DAY" + day_upper

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    videos = []
    text_parts = []
    loaded_bytes = 0
    day_num = int(re.sub(r"\D", "", day_upper) or 0)

    for ts_str in timestamps:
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

        if not clip_path.exists():
            text_parts.append(f"Clip file not found: {clip_path.name}")
            continue

        try:
            clip_force = force_downscale or _budget_forces_downscale(
                clip_path, loaded_bytes, payload_remaining)
            b64, note, raw_bytes = _load_clip_b64(
                clip_path, force_downscale=clip_force)
            if b64 is None:
                text_parts.append(
                    f"Clip {day_upper} {ts_str} ({clip_path.name}): NOT injected — {note}")
                continue
            loaded_bytes += raw_bytes
            videos.append({"b64": b64, "filename": clip_path.name,
                           "raw_bytes": raw_bytes})
            suffix = f" [{note}]" if note else ""
            text_parts.append(
                f"Clip {day_upper} {ts_str} ({clip_path.name}): loaded.{suffix}")
        except Exception as e:
            raise_if_transient(e)
            text_parts.append(f"Error reading {clip_path.name}: {type(e).__name__}")

    summary = (
        f"[Visual Memory] Loaded {len(videos)}/{len(timestamps)} clips.\n"
        + "\n".join(text_parts)
    )
    return {"text": summary, "videos": videos}


@retry_storage
def exec_visual_localize_memory_egolife(
        args: Dict[str, Any],
        clip_index: 'ClipIndex',
        *,
        force_downscale: bool = False,
        payload_remaining: Optional[int] = None,
        cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """EgoLife variant of visual_localize_memory: cut a sub-segment out of
    one clip located via the (day, timestamp) ClipIndex.

    Args:
      day:       'DAY1' — which day the anchor clip belongs to.
      timestamp: 'HH:MM:SS' — a clip START time exactly as it appears in the
                 text memories (EgoLife clips are not 30s-grid aligned, so
                 the anchor must match the index).
      start_sec / end_sec: window in seconds WITHIN that clip, 0<=s<e<=30.
      reason:    optional free-text rationale for transcript debugging.

    The query-time cutoff is enforced on the sub-clip's absolute END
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
    duration = end_sec - start_sec

    hh, mm, ss = m.group(1).zfill(2), m.group(2), m.group(3)
    day_num = int(re.sub(r"\D", "", day_upper) or 0)
    anchor_sec = int(hh) * 3600 + int(mm) * 60 + int(ss)

    # Cutoff on the sub-clip's absolute end (anchor + end_sec), clamped to
    # the parent clip's actual end when the index knows it — ffmpeg cannot
    # serve footage past the file's real end, so a window that nominally
    # overshoots a short clip must not be refused for the overshoot.
    sub_abs_end = anchor_sec + end_sec
    actual_end = clip_index.end_sec_by_hms(day_upper, hh, mm, ss)
    if actual_end is not None:
        sub_abs_end = min(sub_abs_end, actual_end)
    if _clip_beyond_cutoff(day_num, anchor_sec, cutoff_int,
                           end_sec=sub_abs_end):
        return {"text": (
            f"Error: sub-clip {day_upper} {ts_str} [+{start_sec:g}s, +{end_sec:g}s] "
            f"REFUSED — it extends past the query-time cutoff. Choose an "
            f"earlier window or an earlier clip.")}

    clip_path = clip_index.lookup_by_hms(day_upper, hh, mm, ss)
    if clip_path is None:
        return {"text": (f"Error: no clip found for {day_upper} {ts_str} in the "
                         "index. Use a clip START timestamp exactly as it "
                         "appears in the text memories.")}
    if not clip_path.exists():
        return {"text": f"Error: clip file not found: {clip_path.name}"}

    reason = args.get("reason") or ""

    with tempfile.TemporaryDirectory(prefix="vis_localize_ego_") as tmpdir:
        sub_name = f"{clip_path.stem}_{start_sec:g}-{end_sec:g}.mp4"
        sub_path = Path(tmpdir) / sub_name
        ok, err = _ffmpeg_cut(clip_path, sub_path, start_sec, duration)
        if not ok:
            return {"text": (f"Error: ffmpeg failed cutting "
                             f"{clip_path.name}[{start_sec}s-{end_sec}s]: {err}")}
        try:
            sub_force = force_downscale or _budget_forces_downscale(
                sub_path, 0, payload_remaining)
            video_b64, note, raw_bytes = _load_clip_b64(
                sub_path, force_downscale=sub_force)
            if video_b64 is None:
                return {"text": f"Error: sub-clip {sub_name} not injectable — {note}"}
        except Exception as e:
            raise_if_transient(e)
            return {"text": f"Error reading sub-clip {sub_name}: {type(e).__name__}"}

    summary_lines = [
        f"[Visual Localize Memory] Cut 1 sub-clip "
        f"({duration:g}s) from {clip_path.name}.",
        f"  parent: {clip_path.name}  ({day_upper} anchor '{ts_str}')",
        f"  window: [{start_sec:g}s, {end_sec:g}s] within the ~30s clip",
    ]
    if reason:
        summary_lines.append(f"  reason: {reason}")
    if note:
        summary_lines.append(f"  note:   {note}")

    return {
        "text": "\n".join(summary_lines),
        "videos": [{"b64": video_b64, "filename": sub_name,
                    "raw_bytes": raw_bytes}],
    }


# ============================================================
# MM-Lifelong clip index (maps (day_num, clip_num) -> video_path)
# ============================================================


@retry_storage
def exec_visual_memory_mmlifelong(args: Dict[str, Any],
                                   clip_index: 'ClipIndexMMLifelong',
                                   *,
                                   force_downscale: bool = False,
                                   payload_remaining: Optional[int] = None,
                                   cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """
    MM-Lifelong visual memory: lookup clips by 'Day N' + timestamps.
    Returns {"text": summary, "videos": [{"b64": ..., "filename": ...}]}
    """
    day = args.get("day", "")
    if not day or not isinstance(day, str):
        return {"text": "Error: 'day' must be a string like 'Day 4' or 'Day 11'."}

    timestamps = args.get("timestamps", [])
    if not timestamps or not isinstance(timestamps, list):
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS'."}

    # Extract day number from various formats: "Day 4", "day 11", "4", "Day4"
    day_m = re.search(r"(\d+)", day)
    if not day_m:
        return {"text": f"Error: cannot parse day number from '{day}'. Expected 'Day 4', 'Day 11', etc."}
    day_num = int(day_m.group(1))

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    videos = []
    text_parts = []
    loaded_bytes = 0

    for ts_str in timestamps:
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

        if not clip_path.exists():
            text_parts.append(f"Clip file not found: {clip_path.name}")
            continue

        try:
            clip_force = force_downscale or _budget_forces_downscale(
                clip_path, loaded_bytes, payload_remaining)
            b64, note, raw_bytes = _load_clip_b64(
                clip_path, force_downscale=clip_force)
            if b64 is None:
                text_parts.append(
                    f"Clip Day {day_num} {ts_str} ({clip_path.name}): NOT injected — {note}")
                continue
            loaded_bytes += raw_bytes
            videos.append({"b64": b64, "filename": clip_path.name,
                           "raw_bytes": raw_bytes})
            suffix = f" [{note}]" if note else ""
            text_parts.append(
                f"Clip Day {day_num} {ts_str} ({clip_path.name}): loaded.{suffix}")
        except Exception as e:
            raise_if_transient(e)
            text_parts.append(f"Error reading {clip_path.name}: {type(e).__name__}")

    summary = (
        f"[Visual Memory] Loaded {len(videos)}/{len(timestamps)} clips.\n"
        + "\n".join(text_parts)
    )
    return {"text": summary, "videos": videos}


# One-line role hints, injected into the bash/read tool descriptions so the
# model picks the right memory file without extra prompt text.


def build_tools_bash_multimem(memories: List[str],
                              has_visual: bool = False,
                              has_localize: bool = False,
                              visual_style: str = "timestamps") -> List[types.Tool]:
    """Tool declarations for run_eval_all.py (bash-multi-memory mode).

    `bash` + `read` operate inside the virtual memory directory, where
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
    fn_decls = [
        types.FunctionDeclaration(
            name="bash",
            description=(
                "Execute a bash command in the per-question working "
                f"directory. Available memory files: {file_hints}. "
                "Use grep/awk/sed/head/tail/wc/sort/uniq and pipes. "
                "Do NOT use find/locate/python/curl/ffmpeg. The directory is "
                "READ-ONLY — do not write files, and do not call bash just "
                "to echo a note. To read a file with pagination, use the "
                "separate `read` TOOL — `read` is NOT a shell command here."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "command": types.Schema(
                        type="STRING", description="Bash command to execute"),
                    "timeout": types.Schema(
                        type="NUMBER", description="Timeout in seconds (optional)"),
                },
                required=["command"],
            ),
        ),
        types.FunctionDeclaration(
            name="read",
            description=(
                "Read a text file in the working directory with pagination. "
                f"Use offset/limit for large files. Memory files: {file_hints}."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "path": types.Schema(
                        type="STRING",
                        description="File path (relative to the working directory)"),
                    "offset": types.Schema(
                        type="NUMBER", description="Start line (1-indexed, default 1)"),
                    "limit": types.Schema(
                        type="NUMBER", description="Max lines to read (default: to end)"),
                },
                required=["path"],
            ),
        ),
    ]

    if has_visual and visual_style == "timestamps":
        fn_decls.append(types.FunctionDeclaration(
            name="visual_memory",
            description=(
                "Retrieve actual VIDEO CLIPS from specific 30-second segments. "
                "Use when you need to SEE what happened (objects, colors, animations, "
                "spatial relationships). "
                "First locate relevant timestamps via the text memories, then call this. "
                "Timestamps format: 'HH:MM:SS'. Max 5 clips per call."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "timestamps": types.Schema(
                        type="ARRAY",
                        items=types.Schema(type="STRING"),
                        description="List of clip start timestamps, e.g. ['00:01:30', '00:05:00']",
                    ),
                },
                required=["timestamps"],
            ),
        ))
        if has_localize:
            fn_decls.append(types.FunctionDeclaration(
                name="visual_localize_memory",
                description=(
                    "Zoom in to a SHORT SUB-SEGMENT inside one 30-second clip. "
                    "Use this AFTER visual_memory has shown a 30s clip but you need to "
                    "examine a smaller window with higher temporal precision (e.g. seconds 12-18). "
                    "The 30s clip is identified by `timestamp` (HH:MM:SS); the sub-segment is "
                    "given by `start_sec` and `end_sec`, both measured WITHIN that 30s clip. "
                    "Returns one mp4 with the requested window. Note: cuts are made via "
                    "stream-copy and snap to the nearest keyframe at or before start_sec, "
                    "so the actual output may begin up to ~1s earlier than requested — "
                    "that is normal and not an error. Audio is omitted (use the audio "
                    "memory for dialogue or sounds). Counts toward the same per-question "
                    "video budget as visual_memory."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "timestamp": types.Schema(
                            type="STRING",
                            description=(
                                "Anchor timestamp in HH:MM:SS — any timestamp falling inside "
                                "the desired 30s clip works (clip number is floor(seconds/30))."
                            ),
                        ),
                        "start_sec": types.Schema(
                            type="NUMBER",
                            description="Sub-clip start, in seconds within the 30s clip. 0 <= start_sec < 30.",
                        ),
                        "end_sec": types.Schema(
                            type="NUMBER",
                            description="Sub-clip end, in seconds within the 30s clip. start_sec < end_sec <= 30.",
                        ),
                        "reason": types.Schema(
                            type="STRING",
                            description="Optional one-line rationale explaining why this window is needed.",
                        ),
                    },
                    required=["timestamp", "start_sec", "end_sec"],
                ),
            ))
    elif has_visual and visual_style == "egolife":
        fn_decls.append(types.FunctionDeclaration(
            name="visual_memory",
            description=(
                "Retrieve actual VIDEO CLIPS from specific 30-second segments. "
                "Use when you need to SEE what happened (objects, text, visual details). "
                "First locate relevant timestamps via the text memories, then call this. "
                "Provide the day (e.g. 'DAY1') and timestamps (e.g. ['11:09:43']). "
                "Max 5 clips per call."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "day": types.Schema(
                        type="STRING",
                        description="Day label, e.g. 'DAY1', 'DAY3'",
                    ),
                    "timestamps": types.Schema(
                        type="ARRAY",
                        items=types.Schema(type="STRING"),
                        description="List of clip start timestamps, e.g. ['11:09:43', '12:05:00']",
                    ),
                },
                required=["day", "timestamps"],
            ),
        ))
        if has_localize:
            fn_decls.append(types.FunctionDeclaration(
                name="visual_localize_memory",
                description=(
                    "Zoom in to a SHORT SUB-SEGMENT inside one ~30-second clip. "
                    "Use this AFTER visual_memory has shown a clip but you need to "
                    "examine a smaller window with higher temporal precision (e.g. seconds 12-18). "
                    "The clip is identified by `day` + `timestamp` — the timestamp must be a "
                    "clip START time exactly as it appears in the text memories. The sub-segment "
                    "is given by `start_sec` and `end_sec`, measured WITHIN that clip. "
                    "Returns one mp4 with the requested window. Note: cuts snap to the nearest "
                    "keyframe at or before start_sec, so the output may begin up to ~1s earlier "
                    "than requested — that is normal. Audio is omitted (use the audio memory for "
                    "dialogue). Counts toward the same per-question video budget as visual_memory."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "day": types.Schema(
                            type="STRING",
                            description="Day label, e.g. 'DAY1', 'DAY3'",
                        ),
                        "timestamp": types.Schema(
                            type="STRING",
                            description=(
                                "Anchor clip START timestamp in HH:MM:SS, exactly as shown "
                                "in the text memories (e.g. '11:09:43')."
                            ),
                        ),
                        "start_sec": types.Schema(
                            type="NUMBER",
                            description="Sub-clip start, in seconds within the clip. 0 <= start_sec < 30.",
                        ),
                        "end_sec": types.Schema(
                            type="NUMBER",
                            description="Sub-clip end, in seconds within the clip. start_sec < end_sec <= 30.",
                        ),
                        "reason": types.Schema(
                            type="STRING",
                            description="Optional one-line rationale explaining why this window is needed.",
                        ),
                    },
                    required=["day", "timestamp", "start_sec", "end_sec"],
                ),
            ))
    elif has_visual and visual_style == "mmlifelong":
        fn_decls.append(types.FunctionDeclaration(
            name="visual_memory",
            description=(
                "Retrieve actual VIDEO CLIPS from specific 30-second segments. "
                "Use when you need to SEE what happened (objects, text, visual details). "
                "First locate relevant timestamps via the text memories, then call this. "
                "Provide the day (e.g. 'Day 4', 'Day 11') and timestamps (e.g. ['00:02:30']). "
                "Max 5 clips per call."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "day": types.Schema(
                        type="STRING",
                        description="Day label, e.g. 'Day 4', 'Day 11', 'Day 18'",
                    ),
                    "timestamps": types.Schema(
                        type="ARRAY",
                        items=types.Schema(type="STRING"),
                        description="List of clip start timestamps, e.g. ['00:02:30', '01:05:00']",
                    ),
                },
                required=["day", "timestamps"],
            ),
        ))

    return [types.Tool(function_declarations=fn_decls)]
