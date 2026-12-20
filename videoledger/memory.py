"""Isolated memory search and timestamp-based clip lookup."""

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .storage import TRANSIENT, raise_if_transient, retry_storage
from .utils import truncate_for_model


def _build_empty_match_hint(*,
                            has_audio: bool = False,
                            has_ocr: bool = False,
                            has_visual: bool = False) -> str:
    lines = [
        "",
        "[Hint] No matches were found. Before answering, consider:",
        "  * Retry with synonyms / paraphrases / related terms (e.g. broader "
        "verbs, alternative object names, plural/singular, English/Chinese).",
        "  * Use `grep -niE 'kw1|kw2|kw3'` to try several variants at once, "
        "and `-B 1 -A 1` for context.",
    ]
    alt: List[str] = []
    if has_audio:
        alt.append("audio memory (dialogue/speech)")
    if has_ocr:
        alt.append("ocr memory (on-screen text)")
    if has_visual:
        alt.append("visual memory (fine visual detail)")
    if alt:
        lines.append(
            "  * Try a different memory that fits the question better: "
            + ", ".join(alt) + "."
        )
    lines.append(
        "Only fall back to a best-guess answer once the alternate probes are "
        "also empty."
    )
    return "\n".join(lines)


def _looks_like_grep_command(cmd: str) -> bool:
    """True iff `cmd` is a grep pipeline whose empty output is meaningful.

    We only want to attach the "no match" hint when the model was actually
    searching. `cat file.md`, `wc -l`, `head file`, `sed ...`, etc. can
    legitimately return empty for reasons unrelated to a missing keyword.
    """
    return bool(re.search(r"(^|[|;&(\s])grep\b", cmd or ""))


BASH_MEMORY_FILENAMES = {
    "caption": "caption_memory.md",
    "audio": "audio_memory.md",
    "ocr": "ocr_memory.md",
}


_MEMORY_SECTIONS = {
    "caption": (
        "Caption Memory (text narration)\n"
        "Dense narration describing the scene, one line per 30-second clip:\n"
        "    {fmt} — narration.\n"
    ),
    "audio": (
        "Audio Memory (speech/dialogue)\n"
        "Speech transcription, one line per 30-second clip:\n"
        "    {fmt} — dialogue / narration / subtitles.\n"
    ),
    "ocr": (
        "OCR Memory (text in video frames)\n"
        "Text recognized from video frames — signs, subtitles, UI text, "
        "numbers, labels — one line per 30-second clip:\n"
        "    {fmt} — recognized text.\n"
    ),
}


def describe_text_memories(memories: List[str], fmt: str, audio_has_speakers: bool) -> str:
    """Describe only the text files available to the current question."""
    parts = []
    for n, mem in enumerate(memories, start=1):
        section = _MEMORY_SECTIONS[mem].format(fmt=fmt)
        parts.append(f"### {n}. {section}")
        fname = BASH_MEMORY_FILENAMES.get(mem, f"{mem}_memory.md")
        parts.append(f"File in working directory: `{fname}`.\n")
        if mem == "audio" and audio_has_speakers:
            parts.append(
                "Each line shows **who said what** with speaker names — "
                "useful for person identification, exact quotes, and who was "
                "present in a conversation.\n"
            )
        parts.append("\n")
    return "".join(parts)


def text_memory_hints(
    memories: List[str],
    caption_hint: str = "fast probe for events, actions, objects.",
) -> str:
    """Keep search guidance in sync with the available text memories."""
    parts = []
    if "caption" in memories:
        parts.append(f"  - caption: {caption_hint}\n")
    if "audio" in memories:
        parts.append(
            "  - audio: best for dialogue, narration, or spoken content — "
            "go here directly when the question is audio-centric.\n"
        )
    if "ocr" in memories:
        parts.append(
            "  - ocr: best for text visible in frames (signs, subtitles, UI "
            "text, numbers, labels) — go here directly when the question is "
            "about on-screen text.\n"
        )
    return "".join(parts)


@retry_storage
def build_memory_shell(memory_files: Dict[str, Path]) -> List[str]:
    """Build an isolated shell invocation with only this question's memories mounted."""
    bwrap = shutil.which("bwrap")
    busybox = shutil.which("busybox")
    if not bwrap or not busybox:
        raise RuntimeError("Install bubblewrap and a statically linked BusyBox for the memory shell.")
    command = [
        bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--hostname", "memory", "--uid", "0", "--gid", "0", "--cap-drop", "ALL",
        "--setenv", "PATH", "/bin", "--setenv", "LC_ALL", "C",
        "--dir", "/bin", "--ro-bind", busybox, "/bin/busybox", "--dir", "/memory",
        "--dev-bind", "/dev/null", "/dev/null",
    ]
    for tool in ("sh", "awk", "cat", "cut", "grep", "head", "ls", "nl", "sed",
                 "sort", "tail", "tr", "uniq", "wc"):
        command.extend(["--symlink", "busybox", f"/bin/{tool}"])
    for kind, path in memory_files.items():
        command.extend(["--ro-bind", str(path.resolve()), "/memory/" + BASH_MEMORY_FILENAMES[kind]])
    return [*command, "--remount-ro", "/", "--chdir", "/memory", "--", "/bin/sh", "-c"]


def check_memory_shell() -> None:
    """Detect missing namespace support or a dynamic BusyBox before any model call."""
    probe = subprocess.run([*build_memory_shell({}), ":"], capture_output=True, env={})
    if probe.returncode:
        raise RuntimeError("Cannot start the memory shell. Check that bubblewrap can create "
                           "Linux namespaces and that BusyBox is statically linked.")


@retry_storage
def exec_bash(args: Dict[str, Any], shell: List[str], *, has_audio: bool = False,
              has_ocr: bool = False, has_visual: bool = False) -> str:
    cmd = args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return "Error: 'command' must be a non-empty string."
    try:
        timeout = min(60.0, max(0.1, float(args.get("timeout", 60))))
        result = subprocess.run(
            [*shell, cmd], env={}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: memory command timed out after {timeout:g}s."
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        raise_if_transient(exc)
        return f"Error executing memory command ({type(exc).__name__})."
    output = result.stdout.decode("utf-8", errors="replace")
    if result.returncode and output.startswith("bwrap:"):
        for code in TRANSIENT:
            if os.strerror(code) in output:
                raise OSError(code, os.strerror(code))
        return "Error: unable to mount the memory files or start the memory shell."
    text = f"$ {cmd}\n[exit {result.returncode}]\n" + truncate_for_model(output)
    if _looks_like_grep_command(cmd) and not output.strip() and result.returncode in (0, 1):
        text += _build_empty_match_hint(has_audio=has_audio, has_ocr=has_ocr,
                                        has_visual=has_visual)
    return text


@retry_storage
def exec_read(args: Dict[str, Any], memory_files: Dict[str, Path]) -> str:
    """Read one of the enabled memory files by its virtual name."""
    paths = {BASH_MEMORY_FILENAMES[kind]: path for kind, path in memory_files.items()}
    raw = args.get("path")
    if not isinstance(raw, str) or not raw:
        return "Error: 'path' must be a memory filename."
    name = raw.removeprefix("/memory/").removeprefix("./")
    if raw in (".", "/memory", "/memory/"):
        return "\n".join(sorted(paths))
    if name not in paths:
        return "Available files: " + ", ".join(sorted(paths))
    try:
        start = max(0, int(args.get("offset", 1)) - 1)
        limit = args.get("limit")
        stop = None if limit is None else start + max(0, int(limit))
    except (ValueError, TypeError, OverflowError):
        return "Error: offset and limit must be integers."
    lines = paths[name].read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    end = len(lines) if stop is None else min(len(lines), stop)
    return f"// {name}\n// lines {start + 1}-{end} of {len(lines)}\n" + truncate_for_model(
        "".join(lines[start:end])
    )


def _timestamp_to_clip_number(timestamp_str: str) -> Optional[int]:
    """Convert 'HH:MM:SS' to clip number (0-indexed, 30s per clip)."""
    m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})", timestamp_str.strip())
    if not m:
        return None
    h, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (h * 3600 + mm * 60 + ss) // 30


def _clip_beyond_cutoff(day_num: int, start_sec: int,
                        cutoff_int: Optional[int],
                        clip_len_sec: int = 30,
                        *,
                        end_sec: Optional[float] = None) -> bool:
    """True if a clip on DAY `day_num` would extend past the query-time
    cutoff. The clip end is `end_sec` when given (the clip's ACTUAL end from
    the index — EgoLife clips are at most 30s but ~2/3 are shorter and not
    grid-aligned); otherwise the `start_sec + clip_len_sec` upper bound.

    `cutoff_int` uses the same day*1e8 + HHMMSScc integer scheme as
    utils.filter_markdown_by_cutoff. Mirrors the text-memory rule (an entry
    is visible only if its END time <= cutoff), so the visual tools cannot
    serve future footage that the filtered text memories already hide.
    """
    if cutoff_int is None:
        return False
    cut_day = cutoff_int // 10**8
    if day_num != cut_day:
        return day_num > cut_day
    t8 = cutoff_int % 10**8
    cut_sec = ((t8 // 10**6) * 3600
               + ((t8 // 10**4) % 100) * 60
               + ((t8 // 100) % 100)
               + (t8 % 100) / 100)
    clip_end = end_sec if end_sec is not None else start_sec + clip_len_sec
    return clip_end > cut_sec


class ClipIndex:
    """Index built from a 30sec JSON. Maps (DAYn, HHMMSS) to absolute video
    clip path, plus each clip's ACTUAL end time in seconds-of-day (end_time
    from the JSON — clips are at most 30s but most are shorter)."""

    def __init__(self, caption_json_path: Path, clip_root: Path):
        self.clip_root = clip_root.resolve()
        self._index: Dict[Tuple[str, str], Path] = {}
        self._end_sec: Dict[Tuple[str, str], float] = {}
        self._build(caption_json_path)

    @retry_storage
    def _build(self, json_path: Path):
        with open(json_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        for entry in entries:
            date = entry.get("date", "").upper()
            start_raw = str(entry.get("start_time", ""))
            video_path_rel = entry.get("video_path", "")
            if not date or not start_raw or not video_path_rel:
                continue
            # Normalize before keying: some caption JSONs carry unpadded
            # times for single-digit hours ("9493300" = 09:49:33) — raw
            # [:6] would key it as the nonsense 94:93:30. Mirror the
            # zfill(8) end_time handling below.
            start_digits = re.sub(r"\D", "", start_raw)
            hhmmss = start_digits.zfill(8)[:6]
            abs_path = self.clip_root / video_path_rel
            self._index[(date, hhmmss)] = abs_path
            end_digits = re.sub(r"\D", "", str(entry.get("end_time", "")))
            if end_digits:
                t8 = end_digits.zfill(8)[:8]  # HHMMSScc, same as utils.hms
                self._end_sec[(date, hhmmss)] = (
                    int(t8[0:2]) * 3600 + int(t8[2:4]) * 60
                    + int(t8[4:6]) + int(t8[6:8]) / 100)
        logging.getLogger(__name__).info(
            f"ClipIndex: built {len(self._index)} entries "
            f"({len(self._end_sec)} with end times) from {json_path.name}")

    @retry_storage
    def lookup(self, day: str, timestamp_hhmmss: str) -> Optional[Path]:
        path = self._index.get((day.upper(), timestamp_hhmmss))
        if path is None:
            return None
        clip = path.resolve()
        if clip.suffix.lower() != ".mp4" or not clip.is_relative_to(self.clip_root):
            return None
        return clip

    def lookup_by_hms(self, day: str, hh: str, mm: str, ss: str) -> Optional[Path]:
        hhmmss = f"{hh}{mm}{ss}"
        return self.lookup(day, hhmmss)

    def end_sec_by_hms(self, day: str, hh: str, mm: str,
                       ss: str) -> Optional[float]:
        """Clip's actual end (seconds-of-day), or None if unknown."""
        return self._end_sec.get((day.upper(), f"{hh}{mm}{ss}"))


class ClipIndexMMLifelong:
    """Index for MM-Lifelong 30s clips.

    Clip naming: <clip_root>/<day_num>/<day_num>_clip_<NNN>.mp4
    where NNN = start_sec // 30.
    """

    def __init__(self, clip_root: Path):
        self.clip_root = clip_root.resolve()
        self._available: set = set()  # (day_num, clip_num)
        self._build()
        logging.getLogger(__name__).info(
            f"ClipIndexMMLifelong: {len(self._available)} clips from {clip_root}")

    @retry_storage
    def _build(self):
        for day_dir in self.clip_root.iterdir():
            if not day_dir.is_dir() or not day_dir.name.isdigit():
                continue
            day_num = int(day_dir.name)
            for clip_file in day_dir.glob(f"{day_num}_clip_*.mp4"):
                m = re.match(rf"{day_num}_clip_(\d+)\.mp4", clip_file.name)
                if m:
                    self._available.add((day_num, int(m.group(1))))

    def lookup_by_hms(self, day: str, hh: str, mm: str, ss: str) -> Optional[Path]:
        number = re.search(r"\d+", day)
        if number is None:
            return None
        return self.lookup(int(number.group()), int(hh), int(mm), int(ss))

    def end_sec_by_hms(self, day: str, hh: str, mm: str, ss: str) -> Optional[float]:
        # MM-Lifelong uses grid-aligned 30-second clips.
        return None

    @retry_storage
    def lookup(self, day_num: int, hh: int, mm: int, ss: int) -> Optional[Path]:
        """Lookup clip by day number and wall-clock time."""
        clip_num = (hh * 3600 + mm * 60 + ss) // 30
        if (day_num, clip_num) not in self._available:
            return None
        clip = (self.clip_root / str(day_num) / f"{day_num}_clip_{clip_num:03d}.mp4").resolve()
        return clip if clip.is_relative_to(self.clip_root) else None


_MEMORY_ROLE_HINTS = {
    "caption": "scene narration, one line per 30s clip",
    "audio": "speech/dialogue transcription with timestamps",
    "ocr": "text visible in video frames (signs, subtitles, UI text, numbers)",
}


def infer_memory_from_bash_command(cmd: str,
                                   memory_files: Dict[str, Path]) -> Optional[str]:
    """Guess which memory a bash/read command touched, by filename.

    Used only for call_counts bookkeeping.
    """
    if not isinstance(cmd, str) or not cmd:
        return None
    lower = cmd.lower()
    for mem in memory_files.keys():
        fname = BASH_MEMORY_FILENAMES.get(mem, f"{mem}_memory.md")
        if fname.lower() in lower:
            return mem
    return None
