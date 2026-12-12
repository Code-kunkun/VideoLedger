"""OpenAI grading, checkpoints and temporal memory filters."""

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI, OpenAIError

from .storage import append_jsonl, retry_storage, write_text

logger = logging.getLogger(__name__)
_thread_local = threading.local()


def require_api_key(variable: str) -> str:
    key = os.environ.get(variable, "").strip()
    if not key:
        raise ValueError(f"Set {variable} in the environment before running evaluation.")
    return key


def get_openai_client() -> OpenAI:
    """Reuse a public OpenAI client for evaluation and grading in this worker."""
    if not hasattr(_thread_local, "openai"):
        _thread_local.openai = OpenAI(
            api_key=require_api_key("OPENAI_API_KEY"),
            base_url="https://api.openai.com/v1",
            timeout=600.0,
            max_retries=2,
        )
    return _thread_local.openai


# ============================================================
# Text truncation
# ============================================================

TOOL_OUTPUT_MAX_LINES = 2000
TOOL_OUTPUT_MAX_BYTES = 100 * 1024  # 100KB


def truncate_for_model(text: str,
                       max_lines: int = TOOL_OUTPUT_MAX_LINES,
                       max_bytes: int = TOOL_OUTPUT_MAX_BYTES) -> str:
    """Truncate large output to fit model context."""
    out = text
    lines = out.splitlines()
    if len(lines) > max_lines:
        kept = lines[-max_lines:]
        out = (f"[output truncated to last {max_lines} of {len(lines)} lines]\n"
               + "\n".join(kept))
    if len(out.encode("utf-8")) > max_bytes:
        b = out.encode("utf-8")[:max_bytes]
        out = b.decode("utf-8", errors="ignore")
        out += f"\n[output truncated to first {max_bytes} bytes]"
    return out


# ============================================================
# MCQ helpers
# ============================================================

def index_to_letter(i: int) -> str:
    return chr(ord("A") + i)


def choices_letter_map(choices: List[str]) -> Dict[str, str]:
    return {index_to_letter(i): c for i, c in enumerate(choices)}


def extract_choice_letter(text: str, valid_letters: Set[str]) -> Optional[str]:
    """Extract a choice letter from text given valid options."""
    if not text or not valid_letters:
        return None
    letter_class = "".join(sorted(valid_letters))
    head_re = re.compile(rf"\s*\(?([{letter_class}{letter_class.lower()}])[\.\)]?\s*")
    m = head_re.match(text.strip())
    if m:
        return m.group(1).upper()
    word_re = re.compile(rf"\b([{letter_class}])\b")
    m = word_re.search(text)
    if m:
        return m.group(1)
    return None


def extract_final_letter(text: str, valid_letters: Set[str]) -> Optional[str]:
    """Extract prediction: prefer last non-empty line, then full text."""
    if not text:
        return None
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        ll = extract_choice_letter(lines[-1], valid_letters)
        if ll:
            return ll
    return extract_choice_letter(text, valid_letters)


# ============================================================
# JSONL Checkpoint
# ============================================================

class JsonlCheckpoint:
    """Thread-safe append-only JSONL checkpoint with fsync."""

    def __init__(self, path: Path, id_key: str = "ID"):
        self.path = path
        self.id_key = id_key
        retry_storage(self.path.parent.mkdir)(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @retry_storage
    def load_done_ids(self) -> Set[str]:
        ids: Set[str] = set()
        if not self.path.exists():
            return ids
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if self.id_key in obj:
                        ids.add(str(obj[self.id_key]))
                except Exception:
                    continue
        return ids

    def append(self, row: Dict[str, Any]) -> None:
        with self._lock:
            append_jsonl(self.path, row)

    @retry_storage
    def load_all(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        if not self.path.exists():
            return rows
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
        return rows



JUDGE_SYSTEM_PROMPT = """You are an impartial judge evaluating the correctness of a predicted answer against a reference answer for a video understanding question.

Instructions:
1. Focus on the FINAL CONCLUSION or KEY INFORMATION in the predicted answer, not the intermediate reasoning.
2. Apply these criteria:
   - Counting questions: the number must match exactly.
   - Ordering/sequence questions: the sequence must match.
   - Entity recognition: the key entities must be correctly identified.
   - Descriptive/causal questions: the core meaning must align (minor wording differences or extra detail are OK).
   - If the predicted answer contains the correct information as its conclusion, judge it as correct.

Output ONLY a JSON object: {"score": 1} if correct, {"score": 0} if incorrect."""


def judge_answer(question: str, gold_answer: str, predicted_answer: str,
                 model: str = "gpt-5", max_tokens: int = 4096) -> Optional[int]:
    """Use GPT-5 to judge open-ended answer. Returns 1 (correct), 0 (incorrect), or None."""
    if not predicted_answer or not predicted_answer.strip():
        return 0

    pred_for_judge = predicted_answer
    if len(pred_for_judge) > 1500:
        pred_for_judge = "[...truncated...]\n" + predicted_answer[-1500:]

    user_msg = (
        f"Question: {question}\n\n"
        f"Reference answer: {gold_answer}\n\n"
        f"Predicted answer: {pred_for_judge}\n\n"
        f"Judge the predicted answer. Output ONLY: {{\"score\": 1}} or {{\"score\": 0}}"
    )

    try:
        completion = get_openai_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_completion_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except OpenAIError as exc:
        logger.warning("Judge request failed (%s, status %s)", type(exc).__name__,
                       getattr(exc, "status_code", "unknown"))
        return None
    content = completion.choices[0].message.content if completion.choices else None
    if not content or not content.strip():
        return None

    content = content.strip().lower()
    try:
        json_match = re.search(r'\{[^}]*"score"[^}]*\}', content)
        if json_match:
            obj = json.loads(json_match.group())
            if obj.get("score") in (1, "1", True):
                return 1
            return 0
    except Exception:
        pass
    if '"score": 1' in content or '"score":1' in content:
        return 1
    if "incorrect" in content or "wrong" in content:
        return 0
    if "correct" in content and "incorrect" not in content:
        return 1
    return 0


# ============================================================
# Query-time parsing & markdown filtering (egocentric benchmarks)
# ============================================================

_BULLET_FLAT_RE = re.compile(
    r"^- `(?:DAY|Day)(\d+)\s+(\d{2}):(\d{2}):(\d{2})-(\d{2}):(\d{2}):(\d{2})`\s+[-—]\s+"
)

# Single-video timeline without a DAY prefix (m3benchrobot and other
# standard-format caption markdowns): "- `HH:MM:SS-HH:MM:SS` — text".
# Treated as day 0 in the shared day*1e8 + HHMMSScc integer scheme.
_BULLET_PLAIN_RE = re.compile(
    r"^- `(\d{2}):(\d{2}):(\d{2})-(\d{2}):(\d{2}):(\d{2})`\s+[-—]\s+"
)


def egolife_query_time_to_int(date_str: str, time_str: str) -> int:
    """{'date': 'DAY1', 'time': '11210217'} -> 111210217 (day*1e8 + HHMMSScc)."""
    day = re.sub(r"\D", "", str(date_str)) or "0"
    return int(day + str(time_str).zfill(8))


def egolife_query_time_to_label(date_str: str, time_str: str) -> str:
    """Return canonical label: 'DAY1 11:21:02.17'."""
    day = re.sub(r"\D", "", str(date_str)) or "0"
    t8 = str(time_str).zfill(8)
    h, mm, ss, cc = t8[0:2], t8[2:4], t8[4:6], t8[6:8]
    canonical = f"DAY{int(day)} {h}:{mm}:{ss}"
    if cc != "00":
        canonical += f".{cc}"
    return canonical


def _normalize_8digit_time(s: str) -> Optional[str]:
    """Squeeze a candidate time string into an 8-digit HHMMSScc string."""
    digits = re.sub(r"\D", "", s)
    if not digits:
        return None
    if len(digits) > 8:
        digits = digits[:8]
    return digits.zfill(8)


def egolife_qt_to_int_robust(date_str: str, time_str: str) -> int:
    """Robust version handling range values like '12041900-12003000'."""
    day = re.sub(r"\D", "", str(date_str)) or "0"
    raw = str(time_str).strip()
    if "-" in raw:
        parts = [p.strip() for p in raw.split("-") if p.strip()]
        norm_parts = [_normalize_8digit_time(p) for p in parts]
        norm_parts = [p for p in norm_parts if p is not None]
        if not norm_parts:
            return int(day + "00000000")
        chosen = max(norm_parts, key=int)
        return int(day + chosen)
    norm = _normalize_8digit_time(raw)
    if norm is None:
        return int(day + "00000000")
    return int(day + norm)


def egolife_qt_to_label_robust(date_str: str, time_str: str) -> str:
    """Robust label generation handling range values."""
    day = re.sub(r"\D", "", str(date_str)) or "0"
    raw = str(time_str).strip()
    if "-" in raw:
        parts = [p.strip() for p in raw.split("-") if p.strip()]
        norm_parts = [_normalize_8digit_time(p) for p in parts]
        norm_parts = [p for p in norm_parts if p is not None]
        if not norm_parts:
            return f"DAY{int(day)} ?"
        t8 = max(norm_parts, key=int)
    else:
        t8 = _normalize_8digit_time(raw) or "00000000"
    h, mm, ss, cc = t8[0:2], t8[2:4], t8[4:6], t8[6:8]
    canonical = f"DAY{int(day)} {h}:{mm}:{ss}"
    if cc != "00":
        canonical += f".{cc}"
    return canonical


def parse_egomemreason_query_time(s: Any) -> Tuple[int, str]:
    """Parse EgoMemReason query_time ('DAY7, 19:00:00') into (cutoff_int, label)."""
    if isinstance(s, dict):
        day_str = re.sub(r"\D", "", str(s.get("date", "0"))) or "0"
        t_str = str(s.get("time", "0")).zfill(8)
        cutoff_int = int(day_str + t_str)
        h, mm, ss, cc = t_str[0:2], t_str[2:4], t_str[4:6], t_str[6:8]
        canonical = f"DAY{int(day_str)} {h}:{mm}:{ss}"
        if cc != "00":
            canonical += f".{cc}"
        return cutoff_int, canonical

    txt = str(s).strip()
    m = re.match(
        r"^(?:DAY|Day)\s*(\d+)\s*[,\s_]+\s*(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d{1,2}))?$",
        txt,
    )
    if m:
        d, h, mm, ss, cc = m.groups()
        cc_i = int(cc or 0)
        cutoff_int = int(d) * (10 ** 8) + int(f"{int(h):02d}{mm}{ss}{cc_i:02d}")
        canonical = f"DAY{int(d)} {int(h):02d}:{mm}:{ss}"
        if cc_i:
            canonical += f".{cc_i:02d}"
        return cutoff_int, canonical

    m = re.match(r"^(?:DAY|Day)\s*(\d+)\s*[,\s_]+\s*(\d{6,8})$", txt)
    if m:
        d, t = m.group(1), m.group(2)
        if len(t) == 6:
            t = t + "00"
        elif len(t) == 7:
            t = "0" + t
        cutoff_int = int(d) * (10 ** 8) + int(t)
        canonical = f"DAY{int(d)} {t[0:2]}:{t[2:4]}:{t[4:6]}"
        if t[6:8] != "00":
            canonical += f".{t[6:8]}"
        return cutoff_int, canonical

    if txt.isdigit() and len(txt) in (9, 10):
        d = int(txt[:-8])
        t = txt[-8:]
        cutoff_int = int(txt)
        canonical = f"DAY{d} {t[0:2]}:{t[2:4]}:{t[4:6]}"
        if t[6:8] != "00":
            canonical += f".{t[6:8]}"
        return cutoff_int, canonical

    raise ValueError(f"could not parse query-time {s!r}")


def parse_m3robot_timestamp(ts: Any) -> Tuple[int, str, int]:
    """Parse an M3-Bench-Robot question timestamp into
    (cutoff_int, label, cutoff_sec).

    Timestamps are "MM:SS" (occasionally "M:SS"; "HH:MM:SS" also accepted)
    offsets from the start of the single video. cutoff_int uses the shared
    day*1e8 + HHMMSScc integer scheme with day 0, matching the plain
    `HH:MM:SS-HH:MM:SS` caption lines. The annotation's `before_clip` field
    (index of the last fully-ended 30s clip) is exactly reproduced by the
    end_time <= cutoff rule this feeds.
    """
    txt = str(ts).strip()
    parts = txt.split(":")
    if len(parts) == 2:
        h, m, s = 0, int(parts[0]), int(parts[1])
    elif len(parts) == 3:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    else:
        raise ValueError(f"could not parse m3benchrobot timestamp {ts!r}")
    total_sec = h * 3600 + m * 60 + s
    # Normalize (e.g. "75:20" -> 01:15:20).
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    cutoff_int = int(f"{h:02d}{m:02d}{s:02d}00")
    label = f"{h:02d}:{m:02d}:{s:02d}"
    return cutoff_int, label, total_sec


def _line_end_int(line: str) -> Optional[int]:
    """Extract end-time integer from a caption markdown line."""
    m = _BULLET_FLAT_RE.match(line)
    if m:
        d, _sh, _sm, _ss, eh, em, es = m.groups()
        return int(d) * (10 ** 8) + int(f"{eh}{em}{es}00")
    m = _BULLET_PLAIN_RE.match(line)
    if m:
        _sh, _sm, _ss, eh, em, es = m.groups()
        return int(f"{eh}{em}{es}00")
    return None


def _format_int_as_label(key: int) -> str:
    if key < 0:
        return "?"
    t8 = key % (10 ** 8)
    d = key // (10 ** 8)
    cc = t8 % 100
    hms = t8 // 100
    h = hms // 10000
    mm = (hms // 100) % 100
    ss = hms % 100
    # Day 0 = single-video timeline without a DAY prefix (m3benchrobot).
    prefix = f"DAY{d} " if d else ""
    base = f"{prefix}{h:02d}:{mm:02d}:{ss:02d}"
    return base + (f".{cc:02d}" if cc else "")


@retry_storage
def filter_markdown_by_cutoff(
    input_md: Path,
    output_md: Path,
    cutoff_int: int,
    cutoff_canonical: str,
) -> Tuple[int, int, int]:
    """Filter caption markdown so only entries with end_time <= cutoff survive.
    Returns (kept, dropped, ignored)."""
    with open(input_md, "r", encoding="utf-8") as f:
        lines = f.readlines()

    kept_lines: List[str] = []
    kept = 0
    dropped = 0
    ignored = 0
    last_kept_end = -1
    for line in lines:
        end_int = _line_end_int(line)
        if end_int is None:
            ignored += 1
            continue
        if end_int <= cutoff_int:
            kept_lines.append(line.rstrip("\n") + "\n")
            kept += 1
            if end_int > last_kept_end:
                last_kept_end = end_int
        else:
            dropped += 1

    header: List[str] = []
    header.append(f"# Caption memory (filtered to <= {cutoff_canonical})\n\n")
    header.append(f"- Cutoff: **{cutoff_canonical}** (integer key {cutoff_int})\n")
    header.append(f"- Kept entries: **{kept}** (dropped {dropped} future entries)\n")
    if kept_lines:
        header.append(f"- Last kept clip ends at: `{_format_int_as_label(last_kept_end)}`\n")
    header.append("\n---\n\n")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    write_text(output_md, "".join(header + kept_lines))
    return kept, dropped, ignored
