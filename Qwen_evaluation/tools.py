"""Qwen tool schemas, native tool parsing and video retrieval."""

import base64
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from videoledger.storage import retry_storage
from videoledger.memory import (
    BASH_MEMORY_FILENAMES, _MEMORY_ROLE_HINTS, _clip_beyond_cutoff,
    exec_bash, exec_read, infer_memory_from_bash_command, ClipIndex, ClipIndexMMLifelong,
)

MAX_CLIPS_PER_CALL = 5    # max clips visual_memory can return in one call
MAX_TOTAL_VIDEOS = 10     # per-question budget for inline videos


# ============================================================
# Qwen native XML tool-call parsing
# ============================================================

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([\w.-]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r"<parameter=([\w.-]+)>(.*?)</parameter>",
    re.DOTALL,
)


def parse_qwen_tool_calls(content: str) -> List[Dict[str, Any]]:
    """Parse Qwen native <tool_call>...</tool_call> blocks from text."""
    calls: List[Dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(content or ""):
        func_name = m.group(1)
        func_body = m.group(2)
        args: Dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(func_body):
            args[pm.group(1)] = pm.group(2).strip()
        calls.append({"name": func_name, "arguments": args})
    return calls


def has_tool_calls(content: str) -> bool:
    return "<tool_call>" in (content or "")


def openai_tool_calls_to_local(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI-style tool_calls into our local {name, arguments, id} dict."""
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            args = {}
        out.append({"id": tc.get("id"), "name": name, "arguments": args})
    return out


@retry_storage
def tool_visual_memory(args: Dict[str, Any],
                       clip_index: "ClipIndex",
                       cutoff_int: Optional[int] = None) -> Dict[str, Any]:
    """Visual memory: find video clip paths.

    Returns dict with:
      text: human-readable summary
      video_paths: List[Path]
      clip_meta: List[(day, hhmmss, path)]
    """
    day = args.get("day", "")
    if not isinstance(day, str) or not day:
        return {"text": "Error: 'day' must be a string like 'DAY1' or 'Day 4'.",
                "video_paths": [], "clip_meta": []}

    timestamps = _parse_timestamps_arg(args.get("timestamps", []))
    if not timestamps:
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS'.",
                "video_paths": [], "clip_meta": []}

    is_mmlifelong = isinstance(clip_index, ClipIndexMMLifelong)
    if is_mmlifelong:
        m = re.search(r"(\d+)", day)
        day_label = f"Day {int(m.group(1))}" if m else day.strip()
    else:
        day_label = day.upper().strip()
        if not day_label.startswith("DAY"):
            day_label = "DAY" + day_label

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    video_paths: List[Path] = []
    clip_meta: List[Tuple[str, str, Path]] = []
    text_parts: List[str] = []
    # Dedup: multiple timestamps in the same 30s window resolve to the same
    # file; loading the same mp4 twice wastes tokens AND the per-question
    # video budget. Report the duplicate in text so the model sees the hit
    # and doesn't retry with more redundant timestamps.
    seen_paths: Dict[Path, str] = {}

    day_num_m = re.search(r"(\d+)", day_label)
    day_num = int(day_num_m.group(1)) if day_num_m else 0

    for ts_str in timestamps:
        ts_str = ts_str.strip()
        m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})", ts_str)
        if not m:
            text_parts.append(f"Could not parse timestamp '{ts_str}'. Expected 'HH:MM:SS'.")
            continue
        hh, mm, ss = m.group(1).zfill(2), m.group(2), m.group(3)
        # Query-time cutoff: judge against the clip's ACTUAL end when the
        # index knows it (most EgoLife clips are shorter than 30s), falling
        # back to the start+30s upper bound. Mirrors the text-memory filter
        # so the model cannot watch footage its captions already hide.
        start_sec = int(hh) * 3600 + int(mm) * 60 + int(ss)
        clip_end = clip_index.end_sec_by_hms(day_label, hh, mm, ss)
        if _clip_beyond_cutoff(day_num, start_sec, cutoff_int,
                               end_sec=clip_end):
            text_parts.append(
                f"Clip {day_label} {ts_str}: REFUSED — this clip extends "
                f"past the query-time cutoff. Only footage from before the "
                f"cutoff can be watched.")
            continue
        clip_path = clip_index.lookup_by_hms(day_label, hh, mm, ss)
        if clip_path is None:
            text_parts.append(f"No clip found for {day_label} {ts_str} in index.")
            continue
        if not clip_path.exists():
            text_parts.append(f"Clip file not found: {clip_path.name}")
            continue
        if clip_path in seen_paths:
            text_parts.append(
                f"Clip {day_label} {ts_str} ({clip_path.name}): already loaded "
                f"in this call (same 30s window as {seen_paths[clip_path]}); "
                "not re-injected."
            )
            continue
        video_paths.append(clip_path)
        clip_meta.append((day_label, f"{hh}{mm}{ss}", clip_path))
        seen_paths[clip_path] = ts_str
        text_parts.append(f"Clip {day_label} {ts_str} ({clip_path.name}): loaded.")

    summary = (f"[Visual Memory] Loaded {len(video_paths)} unique clip(s) "
               f"from {len(timestamps)} timestamp(s).\n"
               + "\n".join(text_parts))
    return {"text": summary, "video_paths": video_paths, "clip_meta": clip_meta}


@retry_storage
def build_video_user_message(video_paths: List[Path],
                             header: Optional[str] = None) -> Dict[str, Any]:
    """Construct a Qwen-style user message that includes video_url parts.

    These messages are fed back into the conversation after a visual_memory call
    so the model can actually watch the clip(s).
    """
    text = header or f"[Visual memory: {len(video_paths)} video clip(s) for reference]"
    content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for vp in video_paths:
        content.append({
            "type": "video_url",
            "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(vp.read_bytes()).decode("ascii")},
        })
    return {"role": "user", "content": content}


_CLIP_DURATION_SEC = 30


def _timestamp_to_clip_number(timestamp_str: str) -> Optional[int]:
    """Convert 'HH:MM:SS' to clip number (0-indexed, 30s per clip).

    Uses re.search (not re.match) so leading decoration like quotes / brackets
    from a malformed list-literal arg doesn't break parsing.
    """
    if not isinstance(timestamp_str, str):
        return None
    m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})", timestamp_str)
    if not m:
        return None
    h, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (h * 3600 + mm * 60 + ss) // _CLIP_DURATION_SEC


def _parse_timestamps_arg(raw: Any) -> List[str]:
    """Robustly extract HH:MM:SS timestamps from any user-supplied arg.

    Qwen sometimes serializes the `timestamps` parameter as a Python-list-literal
    string (e.g. ``['00:00:00', '00:00:30']``) inside an XML <parameter> block,
    or as a JSON array (``["00:00:00"]``), or as plain comma-separated values
    (``00:00:00, 00:00:30``). All variants — including weird ones like
    ``[00:00:00, 00:00:30]`` (unquoted) — are handled by falling back to a
    regex extraction of `HH:MM:SS` patterns.
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    if not isinstance(raw, str):
        return []
    s = raw.strip()
    if not s:
        return []

    # 1. JSON array
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(t).strip() for t in parsed if str(t).strip()]
    except Exception:
        pass

    # 2. Python list literal (single quotes etc.)
    try:
        import ast as _ast
        parsed = _ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(t).strip() for t in parsed if str(t).strip()]
    except Exception:
        pass

    # 3. Direct regex sweep — works for any decoration / unquoted forms.
    matches = re.findall(r"\d{1,2}:\d{2}:\d{2}", s)
    if matches:
        return matches

    # 4. Last-resort comma split.
    return [t.strip() for t in s.split(",") if t.strip()]


@retry_storage
def tool_visual_memory_clip30s(args: Dict[str, Any],
                                video_dir: Path,
                                video_uid: str,
                                cutoff_sec: Optional[int] = None) -> Dict[str, Any]:
    """Non-ego visual memory: look up `<video_uid>_clip_NNN.mp4` by timestamp.

    Returns {"text": <summary>, "video_paths": [Path, ...]}.
    cutoff_sec (m3benchrobot): refuse any clip whose 30s-grid end would
    extend past this many seconds into the video — mirrors the text-memory
    rule (an entry is visible only if its END time <= cutoff).
    """
    timestamps = _parse_timestamps_arg(args.get("timestamps", []))
    if not timestamps:
        return {"text": "Error: 'timestamps' must be a non-empty list of 'HH:MM:SS'.",
                "video_paths": []}

    clip_dir = video_dir / video_uid
    if not clip_dir.is_dir():
        return {"text": f"Error: video clip directory not found for {video_uid}",
                "video_paths": []}

    if len(timestamps) > MAX_CLIPS_PER_CALL:
        timestamps = timestamps[:MAX_CLIPS_PER_CALL]

    video_paths: List[Path] = []
    text_parts: List[str] = []
    # Dedup: multiple timestamps in the same 30s window resolve to the same
    # file; loading the same mp4 twice wastes tokens AND the per-question
    # video budget. Report the duplicate in text so the model sees the hit
    # and doesn't retry with more redundant timestamps.
    seen_paths: Dict[Path, str] = {}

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
        clip_path = (clip_dir / clip_filename).resolve()
        if not clip_path.is_relative_to(video_dir.resolve()) or not clip_path.is_file():
            text_parts.append(f"Clip not found: {clip_filename} (timestamp '{ts_str}').")
            continue
        if clip_path in seen_paths:
            text_parts.append(
                f"Clip '{ts_str}' ({clip_filename}): already loaded in this "
                f"call (same 30s window as '{seen_paths[clip_path]}'); "
                "not re-injected."
            )
            continue
        video_paths.append(clip_path)
        seen_paths[clip_path] = ts_str
        text_parts.append(f"Clip '{ts_str}' ({clip_filename}): loaded.")

    summary = (f"[Visual Memory] Loaded {len(video_paths)} unique clip(s) "
               f"from {len(timestamps)} timestamp(s).\n"
               + "\n".join(text_parts))
    return {"text": summary, "video_paths": video_paths}


def build_tools_bash_multimem_openai(
    memories: List[str],
    has_visual: bool = False,
    visual_style: str = "clips",
) -> List[Dict[str, Any]]:
    """OpenAI tool schema for bash-multi-memory mode.

    `bash` + `read` operate inside the per-question workdir, where each
    enabled memory is exposed as a fixed filename (caption_memory.md,
    audio_memory.md, ocr_memory.md). visual_memory is the same as the
    unified variant (clips vs day+timestamps).
    """
    file_hints = ", ".join(
        f"{BASH_MEMORY_FILENAMES.get(m, m + '_memory.md')} "
        f"({_MEMORY_ROLE_HINTS.get(m, m)})"
        for m in memories
    )
    schema: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": (
                    "Execute a bash command in the per-question working "
                    "directory. Available memory files: " + file_hints + ". "
                    "Use grep/awk/sed/head/tail/wc/sort/uniq. Do NOT use "
                    "find/locate/python/curl/ffmpeg. The directory is READ-ONLY — "
                    "do not write files, and do not call bash just to echo "
                    "a note. To read a file with pagination, use the "
                    "separate `read` TOOL — `read` is NOT a shell command "
                    "here."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string",
                                    "description": "Bash command to execute"},
                        "timeout": {"type": "number",
                                    "description": "Timeout in seconds"},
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
                    "Read a text file in the working directory. Use "
                    "offset/limit for large files. Memory files: " + file_hints
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string",
                                 "description": "File path (relative to workdir "
                                                "or absolute inside workdir)"},
                        "offset": {"type": "number",
                                   "description": "1-indexed starting line"},
                        "limit": {"type": "number",
                                  "description": "Max lines to read"},
                    },
                    "required": ["path"],
                },
            },
        },
    ]
    if has_visual and visual_style == "clips":
        schema.append({
            "type": "function",
            "function": {
                "name": "visual_memory",
                "description": (
                    "Retrieve VIDEO CLIPS from specific 30-second segments "
                    "of THIS video. First grep captions for candidate "
                    "timestamps, then call this with 'HH:MM:SS'. "
                    f"Max {MAX_CLIPS_PER_CALL} clips per call, "
                    f"{MAX_TOTAL_VIDEOS} total per question."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timestamps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Clip start timestamps, e.g. ['00:01:30']",
                        },
                    },
                    "required": ["timestamps"],
                },
            },
        })
    elif has_visual and visual_style == "day_timestamps":
        schema.append({
            "type": "function",
            "function": {
                "name": "visual_memory",
                "description": (
                    "Retrieve VIDEO CLIPS from specific 30-second segments. "
                    "Provide the day (e.g. 'DAY1' for EgoLife or 'Day 4' for "
                    "MM-Lifelong) and 'HH:MM:SS' timestamps found via captions. "
                    f"Max {MAX_CLIPS_PER_CALL} clips per call, "
                    f"{MAX_TOTAL_VIDEOS} total per question."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "day": {"type": "string",
                                "description": "Day label, e.g. 'DAY1' or 'Day 4'"},
                        "timestamps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Clip start timestamps, e.g. ['11:09:43']",
                        },
                    },
                    "required": ["day", "timestamps"],
                },
            },
        })
    return schema


def execute_tool_call_bash_multimem(
    tc: Dict[str, Any],
    *,
    shell: List[str],
    memory_files: Dict[str, Path],
    visual: Optional[Tuple[str, Any]] = None,
    video_uid: str = "",
    total_videos_injected: int = 0,
    cutoff_int: Optional[int] = None,
) -> Tuple[str, List[Path], List[Tuple[str, str, Path]], Optional[str]]:
    """Execute one tool call in bash-multi-memory mode.

    Returns (text, video_paths, clip_meta, memory_hit) where memory_hit is
    the memory name inferred from a bash/read command (or 'visual' for the
    visual_memory tool). None when unattributable.
    """
    name = tc.get("name")
    args = tc.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}

    if not isinstance(args, dict):
        return "Error: tool arguments must be an object.", [], [], None

    if name == "bash":
        text = exec_bash(
            args, shell,
            has_audio=("audio" in memory_files),
            has_ocr=("ocr" in memory_files),
            has_visual=(visual is not None),
        )
        cmd = args.get("command", "") if isinstance(args, dict) else ""
        return text, [], [], infer_memory_from_bash_command(str(cmd), memory_files)
    if name == "read":
        text = exec_read(args, memory_files)
        raw_path = args.get("path", "") if isinstance(args, dict) else ""
        return text, [], [], infer_memory_from_bash_command(str(raw_path), memory_files)
    if name == "visual_memory" and visual is not None:
        remaining = MAX_TOTAL_VIDEOS - total_videos_injected
        if remaining <= 0:
            return (
                f"Error: video budget exhausted "
                f"({total_videos_injected}/{MAX_TOTAL_VIDEOS} used). "
                "Answer based on information you already have.",
                [], [], "visual",
            )
        style, source = visual
        if style == "clips":
            # Seconds-based cutoff (m3benchrobot): cutoff_int uses the
            # day-0 HHMMSScc integer scheme.
            clips_cutoff_sec: Optional[int] = None
            if cutoff_int is not None:
                _hms = (cutoff_int % 10 ** 8) // 100
                clips_cutoff_sec = ((_hms // 10000) * 3600
                                    + ((_hms // 100) % 100) * 60 + _hms % 100)
            result = tool_visual_memory_clip30s(args, source, video_uid,
                                                cutoff_sec=clips_cutoff_sec)
            clip_meta: List[Tuple[str, str, Path]] = []
        else:
            result = tool_visual_memory(args, source, cutoff_int=cutoff_int)
            clip_meta = result.get("clip_meta", [])
        video_paths = result.get("video_paths", [])
        text = result["text"]
        if len(video_paths) > remaining:
            video_paths = video_paths[:remaining]
            clip_meta = clip_meta[:remaining]
            text += f"\n[Only {remaining} clip(s) loaded due to budget limit.]"
        return text, video_paths, clip_meta, "visual"

    known = ["bash", "read"]
    if visual is not None:
        known.append("visual_memory")
    return (
        f"Error: unknown tool {name!r}. Available: " + ", ".join(known),
        [], [], None,
    )
