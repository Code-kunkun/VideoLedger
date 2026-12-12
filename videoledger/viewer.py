#!/usr/bin/env python3
"""Browse an evaluation transcript and its optional checkpoint in a local web page."""

import argparse
import json
import logging
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from .transcripts import chat_contents

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-benchmark metadata fields that, when present in the joined checkpoint
# sidecar, get rendered in (a) the breakdown panel and (b) the modal meta-grid.
#
# Each entry: (field_name, kind, display_label)
#   kind:
#     'scalar'  - plain string-ish value, used for grouping AND meta-grid chip
#     'list'    - list[str] (e.g. LVBench question_type), exploded for grouping;
#                 each element rendered as a chip in the meta-grid
#     'numeric' - float/int, NOT grouped (raw floats don't bucket); shown in
#                 meta-grid with .toFixed(1)
# Order here = display order in both the breakdown panel and meta-grid.
# Fields that aren't present in any row are skipped automatically.
# ---------------------------------------------------------------------------
JOIN_FIELDS: List[tuple] = [
    # LongVideoBench
    ("topic_category",    "scalar",  "Topic"),
    ("question_category", "scalar",  "QCat"),
    ("level",             "scalar",  "Level"),
    ("duration",          "numeric", "Dur"),
    ("duration_group",    "scalar",  "DurGrp"),
    # LVBench
    ("question_type",     "list",    "QType"),
    ("video_type",        "scalar",  "VType"),
    ("time_reference",    "scalar",  "TimeRef"),
    # Video-MME
    ("domain",            "scalar",  "Domain"),
    ("sub_category",      "scalar",  "SubCat"),
    ("task_type",         "scalar",  "Task"),
    # VideoOdyssey
    ("video_category",    "scalar",  "VidCat"),
    # EgoLife — `type` is the question category (EntityLog / EventRecall /
    # RelationMap / TaskMaster / HabitInsight). `identity` and `cutoff_label`
    # come from the transcripts row, not the checkpoint, so the build step
    # falls back to the transcript dict if the checkpoint sidecar doesn't
    # carry them. `cutoff_label` is high-cardinality and auto-suppressed from
    # the breakdown panel; it stays visible in the modal meta-grid.
    ("type",              "scalar",  "Type"),
    ("identity",          "scalar",  "Identity"),
    ("cutoff_label",      "scalar",  "Cutoff"),
]


# ---------------------------------------------------------------------------
# Predicted-letter extraction
#
# Mirrors the spirit of `extract_final_letter` from the eval pipeline:
#   1. last non-empty line that is exactly one letter -> that letter
#   2. otherwise scan for "answer is X" / "the answer: X" patterns
#   3. otherwise the last standalone uppercase letter in valid range
# ---------------------------------------------------------------------------
_ANS_RES = [
    re.compile(r"\banswer\s*(?:is|:)\s*\(?([A-Z])\)?", re.IGNORECASE),
    re.compile(r"\bfinal\s*answer\s*(?:is|:)\s*\(?([A-Z])\)?", re.IGNORECASE),
    re.compile(r"\boption\s*\(?([A-Z])\)?\b", re.IGNORECASE),
]
_LONE_LETTER_RE = re.compile(r"^\s*\(?([A-Z])\)?\s*[\.\)]?\s*$")
_STANDALONE_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])")


def extract_predicted_letter(text: str, valid: Set[str]) -> Optional[str]:
    if not text or not valid:
        return None
    text = text.strip()
    if not text:
        return None
    # Strategy 1: any non-empty line that is exactly a single letter
    for line in reversed(text.splitlines()):
        m = _LONE_LETTER_RE.match(line)
        if m:
            cand = m.group(1).upper()
            if cand in valid:
                return cand
    # Strategy 2: explicit "answer is X" / "final answer: X" / "option X"
    for pat in _ANS_RES:
        for m in reversed(list(pat.finditer(text))):
            cand = m.group(1).upper()
            if cand in valid:
                return cand
    # Strategy 3: the last standalone uppercase letter that's in the valid set
    matches = _STANDALONE_LETTER_RE.findall(text)
    for cand in reversed(matches):
        if cand.upper() in valid:
            return cand.upper()
    return None


# ---------------------------------------------------------------------------
# Loading + summary
# ---------------------------------------------------------------------------

def load_transcripts(path: str) -> Dict[str, Dict[str, Any]]:
    """Read JSONL into a dict keyed by qid (last writer wins so resumed runs
    are deduplicated)."""
    out: Dict[str, Dict[str, Any]] = {}
    n_skip = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception as e:
                n_skip += 1
                logger.warning(f"Skipping malformed line: {e}")
                continue
            qid = d.get("qid")
            if not qid:
                n_skip += 1
                continue
            out[str(qid)] = d
    if n_skip:
        logger.info(f"Skipped {n_skip} malformed/qid-less lines")
    return out


def load_checkpoint_index(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Optional sidecar — joins benchmark-specific metadata (whatever fields
    are listed in JOIN_FIELDS) by qid. Works for any benchmark's
    checkpoint.jsonl since each row carries an `ID` (or `qid`) field.
    Returns {} if `path` is None or unreadable."""
    if not path or not os.path.exists(path):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                qid = d.get("ID") or d.get("qid")
                if qid:
                    out[str(qid)] = d
    except Exception as e:
        logger.warning(f"Failed to read checkpoint sidecar {path}: {e}")
    return out



def autodetect_checkpoint(transcripts_path: str) -> Optional[str]:
    """Strip a `_transcripts.jsonl` suffix from a transcripts path and probe
    for a sibling `<tag>.checkpoint.jsonl` (or a few common variants).
    Returns the first match or None."""
    base = os.path.abspath(transcripts_path)
    suffixes = ["_transcripts.jsonl", "_transcripts/"]
    tag: Optional[str] = None
    for suf in suffixes:
        if base.endswith(suf):
            tag = base[: -len(suf)]
            break
    if tag is None:
        return None
    candidates = [
        tag + ".checkpoint.jsonl",
        tag + ".checkpoint_gemini_cap.jsonl",
        tag + ".checkpoint_qwen_cap.jsonl",
        tag + ".json",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def build_rows(
    transcripts: Dict[str, Dict[str, Any]],
    checkpoint: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build the per-row list that gets inlined into the page.

    Includes the full `contents` and `system_instruction` per row so the modal
    can render the transcript synchronously without a /transcript fetch.
    For the typical evaluation transcripts JSONL (~14 MB total, ~25 KB
    avg per row), this stays comfortably loadable in a modern browser; the
    `_serialize_part` step in run_eval_all.py already strips video/image bytes
    down to `{mime_type, size_bytes}` so the contents are mostly plain text.
    """
    rows: List[Dict[str, Any]] = []
    for qid, t in transcripts.items():
        choices = t.get("choices") or []
        valid = {chr(ord("A") + i) for i in range(len(choices))}
        gold = (t.get("gold_letter") or "").upper()
        final_text = t.get("final_text")
        meta = checkpoint.get(qid) or {}

        # Prefer the checkpoint's canonical `predicted_letter` / `correct` so
        # the visualizer never disagrees with the eval pipeline's accuracy.
        # `utils.extract_final_letter` (used at eval time) and our local
        # `extract_predicted_letter` use different fallback heuristics — they
        # disagree on edge cases like model output ending in `**B**` markdown
        # bold or stuffed with multiple "Option X" mentions. The checkpoint
        # number is canonical; only fall back to local extraction when the
        # row isn't in the checkpoint sidecar at all.
        if meta and "predicted_letter" in meta:
            pred = meta.get("predicted_letter")
            correct = bool(meta.get("correct"))
        else:
            pred = extract_predicted_letter(final_text or "", valid)
            correct = bool(pred and gold and pred == gold)

        open_ended = t.get("is_open_ended") or meta.get("is_open_ended")
        row = {
            "ID": qid,
            # EgoLife transcripts use `identity` instead of
            # `video_uid`. Fall back so the header pill in the table/modal
            # still renders something meaningful for those rows.
            "video_uid": t.get("video_uid") or t.get("identity") or "",
            "question": t.get("question", ""),
            "choices": choices,
            "gold_letter": gold,
            "model": t.get("model", ""),
            "final_text": final_text,
            "predicted_letter": pred,
            "prediction": final_text if open_ended else pred,
            "reference": meta.get("gold_answer", "") if open_ended else gold,
            "correct": correct,
            "n_iters": t.get("n_iters"),
            "n_visual_calls": t.get("n_visual_calls", 0) or 0,
            "n_visual_localize_calls": t.get("n_localize_calls", t.get("n_visual_localize_calls", 0)) or 0,
            "n_ocr_calls": t.get("n_ocr_calls", 0) or 0,
            "n_audio_calls": t.get("n_audio_calls", 0) or 0,
            "error": t.get("error"),
            # Heavy fields, inlined intentionally — see docstring.
            "system_instruction": t.get("system_instruction") or "",
            "contents": t.get("contents") or chat_contents(t.get("messages", [])),
        }
        for field in ("n_iters", "n_visual_calls", "n_visual_localize_calls", "n_audio_calls", "n_ocr_calls"):
            if row[field] is not None:
                try:
                    row[field] = int(row[field])
                except (TypeError, ValueError, OverflowError):
                    row[field] = 0
        # Optional joined metadata — auto-detected from JOIN_FIELDS so that
        # any benchmark's checkpoint sidecar contributes whatever it has.
        # Fall back to the transcript row when the checkpoint doesn't carry
        # the field (e.g. EgoLife stores `identity` / `cutoff_label` only in
        # the transcripts JSONL).
        for fname, _kind, _label in JOIN_FIELDS:
            if fname in meta:
                row[fname] = meta[fname]
            elif fname in t:
                row[fname] = t[fname]
        rows.append(row)
    # Stable order: by qid for reproducibility
    rows.sort(key=lambda r: str(r["ID"]))
    return rows


def compute_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    no_pred = sum(1 for r in rows if not r["prediction"])
    n_errors = sum(1 for r in rows if r.get("error"))
    called_visual = sum(1 for r in rows if (r.get("n_visual_calls") or 0) > 0)
    called_localize = sum(1 for r in rows if (r.get("n_visual_localize_calls") or 0) > 0)
    called_ocr = sum(1 for r in rows if (r.get("n_ocr_calls") or 0) > 0)
    called_audio = sum(1 for r in rows if (r.get("n_audio_calls") or 0) > 0)

    # Iter histogram: how many questions ran for k iterations?
    by_iters_acc: Dict[str, Dict[str, Any]] = {}
    for k in sorted({int(r.get("n_iters") or 0) for r in rows}):
        nk = sum(1 for r in rows if int(r.get("n_iters") or 0) == k)
        ck = sum(1 for r in rows if int(r.get("n_iters") or 0) == k and r.get("correct"))
        by_iters_acc[str(k)] = {
            "correct": ck, "total": nk,
            "accuracy": round(ck / nk, 4) if nk else 0.0,
        }

    # Generic breakdown driven by JOIN_FIELDS. A 'list' field is exploded so
    # one row contributes to every value bucket (mirrors LVBench's
    # `by_question_type` aggregation in run_eval_all.py:compute_summary).
    breakdowns: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for fname, kind, _label in JOIN_FIELDS:
        if kind == "numeric":
            continue  # numeric joins (e.g. duration float) don't bucket cleanly
        bucket: Dict[str, List[int]] = {}
        any_seen = False
        for r in rows:
            v = r.get(fname)
            if v is None:
                continue
            any_seen = True
            ok = bool(r.get("correct"))
            if kind == "list":
                vals = list(v) if isinstance(v, (list, tuple)) else [v]
                if not vals:
                    vals = ["Unknown"]
            else:
                vals = [str(v) if v != "" else "Unknown"]
            for k in vals:
                k = str(k) if k != "" else "Unknown"
                cnt = bucket.setdefault(k, [0, 0])
                cnt[1] += 1
                if ok:
                    cnt[0] += 1
        if any_seen:
            # Suppress useless breakdowns: anything with too many unique buckets
            # (e.g. LVBench's `time_reference` is per-question and produces
            # ~1500 buckets, which is unreadable). Still keep the field in the
            # meta-grid for per-row inspection.
            MAX_BUCKETS = 25
            if len(bucket) > MAX_BUCKETS:
                continue
            breakdowns[fname] = {
                k: {
                    "correct": c, "total": n,
                    "accuracy": round(c / n, 4) if n else 0.0,
                }
                for k, (c, n) in bucket.items()
            }

    return {
        "total": total,
        "correct": correct,
        "no_pred": no_pred,
        "n_errors": n_errors,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "called_visual": called_visual,
        "called_localize": called_localize,
        "called_ocr": called_ocr,
        "called_audio": called_audio,
        "by_n_iters": by_iters_acc,
        # Generic — one entry per JOIN_FIELDS row that had data. JS renders
        # every key here as a breakdown block (in JOIN_FIELDS order, which
        # we re-impose on the JS side via field_order).
        "breakdowns": breakdowns,
        "field_order": [f[0] for f in JOIN_FIELDS],
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>VideoLedger Transcripts Viewer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f5f5f5; color: #333; }
.container { max-width: 1500px; margin: 0 auto; padding: 16px; }
h1 { margin-bottom: 12px; font-size: 1.5rem; }
.meta-line { color: #666; font-size: 0.8rem; margin-bottom: 12px; word-break: break-all; }
.panel { background: #fff; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
.stats-row { display: flex; gap: 18px; flex-wrap: wrap; align-items: center; }
.stat { text-align: center; min-width: 80px; }
.stat .val { font-size: 1.6rem; font-weight: 700; color: #2563eb; }
.stat .label { font-size: 0.72rem; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }
.breakdown { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 8px; font-size: 0.8rem; }
.breakdown details { background: #fafbfc; border: 1px solid #e5e7eb; border-radius: 6px; padding: 6px 10px; min-width: 220px; }
.breakdown summary { cursor: pointer; font-weight: 600; color: #374151; }
.breakdown table { width: 100%; margin-top: 6px; border-collapse: collapse; }
.breakdown td { padding: 2px 4px; font-size: 0.75rem; }
.breakdown td.acc { text-align: right; font-family: ui-monospace, Menlo, monospace; }
.filters { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.filters input, .filters select { padding: 6px 10px; border: 1px solid #ddd; border-radius: 4px; font-size: 0.85rem; }
.filters input { width: 280px; }
table.list { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
table.list th, table.list td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #eee; font-size: 0.82rem; vertical-align: top; }
table.list th { background: #f8f9fa; font-weight: 600; position: sticky; top: 0; }
table.list tr:hover { background: #f0f7ff; cursor: pointer; }
table.list tr.correct td:first-child { border-left: 3px solid #22c55e; }
table.list tr.incorrect td:first-child { border-left: 3px solid #ef4444; }
table.list tr.no-pred td:first-child { border-left: 3px solid #fbbf24; }
table.list tr.error-row td:first-child { border-left: 3px solid #ef4444; background: #fff5f5; }
.badge { display: inline-block; padding: 2px 6px; border-radius: 3px; font-size: 0.7rem; font-weight: 600; }
.badge-ok { background: #dcfce7; color: #166534; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.badge-null { background: #fef3c7; color: #92400e; }
.badge-tool { background: #e0e7ff; color: #3730a3; margin-right: 2px; }
.badge-tool.ocr { background: #fce7f3; color: #9d174d; }
.badge-tool.audio { background: #fde68a; color: #92400e; }
.badge-tool.loc { background: #ccfbf1; color: #115e59; }
.badge-err { background: #fee2e2; color: #991b1b; }
.chip { display: inline-block; padding: 1px 6px; background: #eef2ff; color: #3730a3; border-radius: 3px; font-size: 0.7rem; }
.pagination { margin: 12px 0; display: flex; gap: 8px; justify-content: center; align-items: center; }
.pagination button { padding: 6px 12px; border: 1px solid #ddd; background: #fff; border-radius: 4px; cursor: pointer; }
.pagination button:disabled { opacity: 0.4; cursor: not-allowed; }
.pagination span { font-size: 0.85rem; color: #666; }
.modal-overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.5); z-index: 1000; overflow-y: auto; }
.modal-overlay.active { display: block; }
.modal { background: #fff; max-width: 1100px; margin: 32px auto; border-radius: 12px; padding: 24px; position: relative; }
.modal-close { position: absolute; top: 12px; right: 16px; font-size: 1.5rem; cursor: pointer; color: #666; }
.modal h2 { margin-bottom: 12px; font-size: 1.1rem; }
.meta-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 16px; margin-bottom: 14px; font-size: 0.85rem; }
.meta-grid .label { font-weight: 600; color: #555; }
.choices { margin: 12px 0; }
.choices .choice { padding: 6px 10px; margin-bottom: 4px; border-left: 3px solid #ddd; background: #fafbfc; border-radius: 0 4px 4px 0; font-size: 0.85rem; }
.choices .choice.gold { border-left-color: #22c55e; background: #ecfdf5; }
.choices .choice.pred-wrong { border-left-color: #ef4444; background: #fef2f2; }
.response-box { background: #f0fdf4; border-left: 3px solid #16a34a; padding: 10px 14px; border-radius: 0 6px 6px 0; white-space: pre-wrap; word-break: break-word; font-size: 0.85rem; max-height: 360px; overflow-y: auto; }
.error-box { background: #fef2f2; border-left: 3px solid #ef4444; padding: 10px 14px; border-radius: 0 6px 6px 0; white-space: pre-wrap; word-break: break-word; font-size: 0.85rem; color: #991b1b; }
.transcript { margin-top: 14px; }
.transcript h3 { margin-bottom: 8px; }
.transcript .system-block { background: #fafbfc; border: 1px solid #e5e7eb; border-radius: 6px; padding: 6px 10px; margin-bottom: 10px; font-size: 0.78rem; }
.transcript .system-block summary { cursor: pointer; font-weight: 600; color: #374151; }
.transcript .system-block pre { white-space: pre-wrap; word-break: break-word; margin-top: 6px; max-height: 300px; overflow-y: auto; background: #fff; padding: 6px 8px; border-radius: 4px; }
.turn { margin: 6px 0; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem; }
.turn .turn-head { font-size: 0.7rem; color: #555; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; font-weight: 600; }
.turn-user { background: #f0f9ff; border-left: 3px solid #0284c7; }
.turn-model { background: #fffbeb; border-left: 3px solid #d97706; }
.turn-tool { background: #ecfdf5; border-left: 3px solid #16a34a; }
.part-text { white-space: pre-wrap; word-break: break-word; }
.part-fc { background: #f5f3ff; padding: 6px 8px; border-radius: 4px; margin: 4px 0; }
.part-fc .fc-name { font-family: ui-monospace, Menlo, monospace; font-weight: 600; color: #6d28d9; }
.part-fr { background: #f0fdf4; padding: 6px 8px; border-radius: 4px; margin: 4px 0; }
.part-fr .fr-name { font-family: ui-monospace, Menlo, monospace; font-weight: 600; color: #15803d; }
.part-fc pre, .part-fr pre { white-space: pre-wrap; word-break: break-word; font-size: 0.78rem; max-height: 300px; overflow-y: auto; background: #fff; padding: 4px 6px; border-radius: 3px; margin-top: 4px; font-family: ui-monospace, Menlo, monospace; }
.part-inl { color: #6b7280; font-style: italic; font-size: 0.78rem; padding: 4px 0; }
.transcript-loading { color: #6b7280; font-style: italic; }
.transcript-empty { color: #6b7280; font-style: italic; padding: 6px 0; }
</style>
</head>
<body>
<!-- INJECT_DATA -->
<div class="container">
  <h1 id="page-title">VideoLedger Transcripts Viewer</h1>
  <div class="meta-line" id="meta-line"></div>

  <div class="panel">
    <div class="stats-row" id="stats-row"></div>
    <div class="breakdown" id="breakdown"></div>
  </div>

  <div class="panel filters">
    <input type="text" id="search" placeholder="Search question / video_uid / qid / final_text..." oninput="applyFilters()">
    <select id="filter-correct" onchange="applyFilters()">
      <option value="">All results</option>
      <option value="correct">Correct only</option>
      <option value="incorrect">Incorrect only</option>
      <option value="null">No prediction</option>
      <option value="error">Has error</option>
    </select>
    <select id="filter-tool" onchange="applyFilters()">
      <option value="">All tool usage</option>
      <option value="visual">Visual called</option>
      <option value="localize">Localize called</option>
      <option value="ocr">OCR called</option>
      <option value="audio">Audio called</option>
      <option value="none">No tools called</option>
    </select>
    <select id="filter-iters" onchange="applyFilters()">
      <option value="">All iters</option>
    </select>
    <select id="filter-qtype" onchange="applyFilters()" style="display:none;">
      <option value="">All question types</option>
    </select>
  </div>

  <div id="table-container"></div>
  <div class="pagination" id="pagination"></div>
</div>

<div class="modal-overlay" id="modal-overlay" onclick="closeModal(event)">
  <div class="modal">
    <span class="modal-close" onclick="document.getElementById('modal-overlay').classList.remove('active')">&times;</span>
    <div id="modal-content"></div>
  </div>
</div>

<script>
const DATA = window.__DATA__ || [];
const STATS = window.__STATS__ || {};
const META = window.__META__ || {};

let filtered = [];
const PAGE_SIZE = 50;
let currentPage = 0;

function escHtml(s) {
  if (s === null || s === undefined) return '';
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function init() {
  // Title gets a benchmark hint when we can guess one from the filename.
  const fn = META.data_filename || '';
  let benchHint = '';
  for (const b of ['lvbench','longvideobench','videoodyssey','videomme','egolife','egor1bench','egomemreason','mmlifelong','m3benchrobot','scalelong']) {
    if (fn.toLowerCase().startsWith(b)) { benchHint = b; break; }
  }
  if (benchHint) {
    document.getElementById('page-title').textContent =
      `${benchHint} — VideoLedger Transcripts Viewer`;
    document.title = `${benchHint} — VideoLedger Transcripts Viewer`;
  }
  document.getElementById('meta-line').textContent =
    `${fn}  —  ${DATA.length} rows  —  model: ${META.model || ''}`;
  renderStats();
  populateFilters();
  applyFilters();
}

function renderStats() {
  const s = STATS;
  document.getElementById('stats-row').innerHTML = `
    <div class="stat"><div class="val">${s.total}</div><div class="label">Total</div></div>
    <div class="stat"><div class="val">${s.correct}</div><div class="label">Correct</div></div>
    <div class="stat"><div class="val">${(s.accuracy*100).toFixed(2)}%</div><div class="label">Accuracy</div></div>
    <div class="stat"><div class="val">${s.no_pred}</div><div class="label">No Pred</div></div>
    <div class="stat"><div class="val">${s.n_errors || 0}</div><div class="label">Errors</div></div>
    <div class="stat"><div class="val">${s.called_visual}</div><div class="label">Visual Called</div></div>
    <div class="stat"><div class="val">${s.called_localize || 0}</div><div class="label">Localize Called</div></div>
    <div class="stat"><div class="val">${s.called_ocr}</div><div class="label">OCR Called</div></div>
    <div class="stat"><div class="val">${s.called_audio}</div><div class="label">Audio Called</div></div>
  `;

  const bd = document.getElementById('breakdown');
  let html = breakdownBlock('By n_iters', s.by_n_iters);
  // Iterate JOIN_FIELDS in declared order, but only show fields that have data.
  const order = s.field_order || [];
  const breakdowns = s.breakdowns || {};
  order.forEach(f => {
    if (breakdowns[f]) {
      html += breakdownBlock(`By ${f}`, breakdowns[f]);
    }
  });
  bd.innerHTML = html;
}

function breakdownBlock(title, obj) {
  if (!obj) return '';
  const keys = Object.keys(obj);
  if (!keys.length) return '';
  // numeric sort if all keys parse as ints
  const allInt = keys.every(k => /^-?\d+$/.test(k));
  keys.sort(allInt ? (a,b) => Number(a)-Number(b) : undefined);
  let rows = '';
  keys.forEach(k => {
    const v = obj[k];
    rows += `<tr><td>${escHtml(k)}</td><td class="acc">${v.correct}/${v.total}</td><td class="acc">${(v.accuracy*100).toFixed(1)}%</td></tr>`;
  });
  return `<details><summary>${escHtml(title)}</summary><table>${rows}</table></details>`;
}

// "Question-type-like" field candidates, in priority order. The first one
// that has any data in DATA wins and becomes the active filter field.
//   - LVBench:        question_type   (list[str])
//   - LongVideoBench: question_category (str)
//   - VideoMME:       task_type        (str)
//   - VideoOdyssey:   video_category   (str) — fallback, not strictly q-type
const QTYPE_CANDIDATES = [
  'question_type', 'question_category', 'task_type',
  'type',           // EgoLife (EntityLog/EventRecall/RelationMap/TaskMaster/HabitInsight)
  'sub_category', 'video_category',
];
let QTYPE_FIELD = null;
let QTYPE_IS_LIST = false;

function detectQtypeField() {
  for (const f of QTYPE_CANDIDATES) {
    for (const d of DATA) {
      const v = d[f];
      if (v === null || v === undefined || v === '') continue;
      if (Array.isArray(v) && v.length === 0) continue;
      QTYPE_FIELD = f;
      QTYPE_IS_LIST = Array.isArray(v);
      return;
    }
  }
}

function populateFilters() {
  const iters = new Set();
  DATA.forEach(d => {
    if (d.n_iters !== null && d.n_iters !== undefined) iters.add(String(d.n_iters));
  });
  const sel = document.getElementById('filter-iters');
  [...iters].sort((a,b) => Number(a) - Number(b)).forEach(v => {
    const o = document.createElement('option');
    o.value = v; o.textContent = `iters=${v}`;
    sel.appendChild(o);
  });

  // Question-type filter — auto-detect which join field this benchmark uses.
  detectQtypeField();
  const qtSel = document.getElementById('filter-qtype');
  if (!QTYPE_FIELD) {
    qtSel.style.display = 'none';
    return;
  }
  qtSel.style.display = '';
  qtSel.options[0].textContent = `All ${QTYPE_FIELD}`;
  const qtypes = new Set();
  DATA.forEach(d => {
    const v = d[QTYPE_FIELD];
    if (v === null || v === undefined) return;
    if (Array.isArray(v)) {
      v.forEach(x => { if (x !== null && x !== undefined && x !== '') qtypes.add(String(x)); });
    } else if (v !== '') {
      qtypes.add(String(v));
    }
  });
  [...qtypes].sort().forEach(v => {
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    qtSel.appendChild(o);
  });
}

function applyFilters() {
  const search = document.getElementById('search').value.toLowerCase();
  const correctF = document.getElementById('filter-correct').value;
  const toolF = document.getElementById('filter-tool').value;
  const itersF = document.getElementById('filter-iters').value;
  const qtypeF = document.getElementById('filter-qtype').value;

  filtered = DATA.filter(d => {
    if (search) {
      const hay = `${d.question||''} ${d.video_uid||''} ${d.ID||''} ${d.final_text||''}`.toLowerCase();
      if (!hay.includes(search)) return false;
    }
    if (correctF === 'correct' && !d.correct) return false;
    if (correctF === 'incorrect' && (d.correct || !d.prediction)) return false;
    if (correctF === 'null' && d.prediction) return false;
    if (correctF === 'error' && !d.error) return false;
    const nv = d.n_visual_calls || 0;
    const no = d.n_ocr_calls || 0;
    const na = d.n_audio_calls || 0;
    const nl = d.n_visual_localize_calls || 0;
    if (toolF === 'visual' && nv === 0) return false;
    if (toolF === 'localize' && nl === 0) return false;
    if (toolF === 'ocr' && no === 0) return false;
    if (toolF === 'audio' && na === 0) return false;
    if (toolF === 'none' && (nv + no + na + nl) > 0) return false;
    if (itersF !== '' && String(d.n_iters) !== itersF) return false;
    if (QTYPE_FIELD && qtypeF) {
      const v = d[QTYPE_FIELD];
      if (v === null || v === undefined) return false;
      if (Array.isArray(v)) {
        // For LVBench's list-valued question_type a row matches if the
        // selected value appears anywhere in its list.
        if (!v.map(String).includes(qtypeF)) return false;
      } else {
        if (String(v) !== qtypeF) return false;
      }
    }
    return true;
  });
  currentPage = 0;
  renderTable();
  renderPagination();
}

function renderTable() {
  const start = currentPage * PAGE_SIZE;
  const page = filtered.slice(start, start + PAGE_SIZE);
  let html = `<table class="list"><thead><tr>
    <th>#</th><th>qid</th><th>Question</th>
    <th>Gold</th><th>Pred</th><th>Tools</th><th>Iters</th><th>Status</th>
  </tr></thead><tbody>`;
  page.forEach((d, i) => {
    let cls = '';
    if (d.error) cls = 'error-row';
    else if (!d.prediction) cls = 'no-pred';
    else cls = d.correct ? 'correct' : 'incorrect';

    let predBadge;
    if (!d.prediction) predBadge = `<span class="badge badge-null">null</span>`;
    else if (d.correct) predBadge = `<span class="badge badge-ok">${escHtml(d.prediction)}</span>`;
    else predBadge = `<span class="badge badge-fail">${escHtml(d.prediction)}</span>`;

    const tools = [];
    if (d.n_visual_calls > 0) tools.push(`<span class="badge badge-tool" title="visual ${d.n_visual_calls}×">V${d.n_visual_calls>1?'×'+d.n_visual_calls:''}</span>`);
    if (d.n_visual_localize_calls > 0) tools.push(`<span class="badge badge-tool loc" title="localize ${d.n_visual_localize_calls}×">L${d.n_visual_localize_calls>1?'×'+d.n_visual_localize_calls:''}</span>`);
    if (d.n_ocr_calls > 0) tools.push(`<span class="badge badge-tool ocr" title="ocr ${d.n_ocr_calls}×">O${d.n_ocr_calls>1?'×'+d.n_ocr_calls:''}</span>`);
    if (d.n_audio_calls > 0) tools.push(`<span class="badge badge-tool audio" title="audio ${d.n_audio_calls}×">A${d.n_audio_calls>1?'×'+d.n_audio_calls:''}</span>`);

    let status = '';
    if (d.error) status = `<span class="badge badge-err" title="${escHtml(d.error)}">err</span>`;
    else if (!d.prediction) status = `<span class="badge badge-null">no pred</span>`;
    else status = d.correct
        ? `<span class="badge badge-ok">ok</span>`
        : `<span class="badge badge-fail">wrong</span>`;

    const q = d.question || '';
    html += `<tr class="${cls}" onclick="showDetail(${start + i})">
      <td>${start + i + 1}</td>
      <td><code>${escHtml(d.ID || '')}</code></td>
      <td>${escHtml(q.substring(0, 110))}${q.length > 110 ? '…' : ''}</td>
      <td><strong>${escHtml(d.reference || '')}</strong></td>
      <td>${predBadge}</td>
      <td>${tools.join(' ')}</td>
      <td>${d.n_iters ?? ''}</td>
      <td>${status}</td>
    </tr>`;
  });
  html += '</tbody></table>';
  if (!page.length) html = '<div class="panel"><em>No results match the current filters.</em></div>';
  document.getElementById('table-container').innerHTML = html;
}

function renderPagination() {
  const totalPages = Math.ceil(filtered.length / PAGE_SIZE);
  const el = document.getElementById('pagination');
  if (totalPages <= 1) { el.innerHTML = `<span>${filtered.length} results</span>`; return; }
  let html = `<span>${filtered.length} results</span>`;
  html += `<button onclick="goPage(0)" ${currentPage===0?'disabled':''}>&laquo;</button>`;
  html += `<button onclick="goPage(${currentPage-1})" ${currentPage===0?'disabled':''}>&lsaquo;</button>`;
  html += `<span>Page ${currentPage+1} / ${totalPages}</span>`;
  html += `<button onclick="goPage(${currentPage+1})" ${currentPage>=totalPages-1?'disabled':''}>&rsaquo;</button>`;
  html += `<button onclick="goPage(${totalPages-1})" ${currentPage>=totalPages-1?'disabled':''}>&raquo;</button>`;
  el.innerHTML = html;
}

function goPage(p) { currentPage = Math.max(0, p); renderTable(); renderPagination(); window.scrollTo(0, 0); }

function showDetail(idx) {
  const d = filtered[idx];
  if (!d) return;
  const goldIdx = (d.gold_letter || '').charCodeAt(0) - 65;
  const predIdx = (d.predicted_letter || '').charCodeAt(0) - 65;
  let choicesHtml = '';
  (d.choices || []).forEach((c, i) => {
    const letter = String.fromCharCode(65 + i);
    let cls = '';
    if (i === goldIdx) cls = 'gold';
    else if (i === predIdx && !d.correct) cls = 'pred-wrong';
    choicesHtml += `<div class="choice ${cls}"><strong>${letter}.</strong> ${escHtml(c)}</div>`;
  });

  const predBadge = !d.prediction
    ? '<span class="badge badge-null">null</span>'
    : (d.correct
        ? `<span class="badge badge-ok">${escHtml(d.prediction)} ✓</span>`
        : `<span class="badge badge-fail">${escHtml(d.prediction)} ✗</span>`);

  let html = `<h2>${escHtml(d.ID || '')} <span style="color:#888;font-weight:400;">(${escHtml(d.video_uid || '')})</span></h2>`;
  html += `<div class="meta-grid">
    <div><span class="label">Question:</span> ${escHtml(d.question || '')}</div>
    <div><span class="label">Gold:</span> <strong>${escHtml(d.reference || '')}</strong> &nbsp; <span class="label">Pred:</span> ${predBadge}</div>
    <div><span class="label">Tool calls:</span>
         visual=${d.n_visual_calls || 0}, localize=${d.n_visual_localize_calls || 0}, ocr=${d.n_ocr_calls || 0}, audio=${d.n_audio_calls || 0}
         &nbsp; <span class="label">Iters:</span> ${d.n_iters ?? ''}</div>
    <div><span class="label">Model:</span> ${escHtml(d.model || '')}</div>`;
  // Optional joined-from-checkpoint metadata. Iterates META.field_specs
  // (mirror of Python's JOIN_FIELDS) so any benchmark's metadata renders
  // without having to teach the JS its key names.
  const joinBits = [];
  (META.field_specs || []).forEach(spec => {
    const [key, kind, label] = spec;
    const v = d[key];
    if (v === null || v === undefined || v === '') return;
    if (kind === 'list') {
      const arr = Array.isArray(v) ? v : [v];
      if (!arr.length) return;
      const chips = arr.map(x => `<span class="chip">${escHtml(String(x))}</span>`).join(' ');
      joinBits.push(`<span class="label">${escHtml(label)}:</span> ${chips}`);
    } else if (kind === 'numeric') {
      const num = (typeof v === 'number') ? v.toFixed(1) : String(v);
      joinBits.push(`<span class="label">${escHtml(label)}:</span> ${escHtml(num)}`);
    } else {
      joinBits.push(`<span class="label">${escHtml(label)}:</span> <span class="chip">${escHtml(String(v))}</span>`);
    }
  });
  if (joinBits.length) html += `<div>${joinBits.join(' &nbsp; ')}</div>`;
  html += `</div>`;

  if (choicesHtml) html += `<div class="choices"><h3>Choices</h3>${choicesHtml}</div>`;

  if (d.final_text) {
    html += `<h3 style="margin-top:14px;">Final Response</h3><div class="response-box">${escHtml(d.final_text)}</div>`;
  }
  if (d.error) {
    html += `<h3 style="margin-top:14px;">Error</h3><div class="error-box">${escHtml(d.error)}</div>`;
  }

  // Transcript section — rendered synchronously from the inlined row.
  // (We used to lazy-fetch /transcript but the row already carries
  //  contents + system_instruction, so render in place.)
  html += `<div class="transcript">${renderTranscript(d)}</div>`;

  document.getElementById('modal-content').innerHTML = html;
  document.getElementById('modal-overlay').classList.add('active');
}

function renderTranscript(t) {
  const contents = (t && t.contents) || [];
  let html = '<h3>Transcript';
  const summaryBits = [];
  if (typeof t.n_iters === 'number') summaryBits.push(`${t.n_iters} iters`);
  const tools = [];
  if (t.n_visual_calls) tools.push(`visual=${t.n_visual_calls}`);
  if (t.n_visual_localize_calls) tools.push(`localize=${t.n_visual_localize_calls}`);
  if (t.n_ocr_calls) tools.push(`ocr=${t.n_ocr_calls}`);
  if (t.n_audio_calls) tools.push(`audio=${t.n_audio_calls}`);
  if (tools.length) summaryBits.push(tools.join(', '));
  summaryBits.push(`${contents.length} turns`);
  html += ` <span style="color:#666;font-weight:400;font-size:0.78rem;">— ${escHtml(summaryBits.join(' · '))}</span>`;
  html += '</h3>';

  if (t.system_instruction) {
    html += `<details class="system-block"><summary>system instruction (${t.system_instruction.length} chars)</summary><pre>${escHtml(t.system_instruction)}</pre></details>`;
  }

  if (!contents.length) {
    html += '<div class="transcript-empty">[empty transcript — contents field is missing or []]</div>';
    return html;
  }

  contents.forEach((c, i) => {
    const role = c.role || 'unknown';
    const parts = c.parts || [];
    const isToolResp = role === 'user' && parts.length > 0 &&
                       parts.every(p => p && p.function_response);
    const turnCls = isToolResp ? 'turn-tool' : ('turn-' + (['user', 'model'].includes(role) ? role : 'unknown'));
    const head = isToolResp ? `tool result (turn ${i + 1})` : `${role} (turn ${i + 1})`;

    let body = '';
    parts.forEach(p => {
      if (p.text !== undefined) {
        body += `<div class="part-text">${escHtml(p.text)}</div>`;
      }
      if (p.function_call) {
        const args = p.function_call.args || {};
        let argsStr;
        try { argsStr = JSON.stringify(args, null, 2); }
        catch (_) { argsStr = String(args); }
        body += `<div class="part-fc">→ <span class="fc-name">${escHtml(p.function_call.name || '')}</span>(<pre>${escHtml(argsStr)}</pre>)</div>`;
      }
      if (p.function_response) {
        const resp = p.function_response.response || {};
        let result;
        if (typeof resp.result === 'string') {
          result = resp.result;
        } else {
          try { result = JSON.stringify(resp, null, 2); }
          catch (_) { result = String(resp); }
        }
        body += `<div class="part-fr">← <span class="fr-name">${escHtml(p.function_response.name || '')}</span><pre>${escHtml(result)}</pre></div>`;
      }
      if (p.inline_data) {
        body += `<div class="part-inl">[inline_data ${escHtml(p.inline_data.mime_type || '')} · ${escHtml(p.inline_data.size_bytes ?? 0)} bytes]</div>`;
      }
    });
    if (!body) body = '<div class="transcript-empty">[empty turn]</div>';
    html += `<div class="turn ${turnCls}"><div class="turn-head">${escHtml(head)}</div>${body}</div>`;
  });

  if (t.error) {
    html += `<div class="error-box" style="margin-top:8px;">${escHtml(t.error)}</div>`;
  }
  return html;
}

function closeModal(e) {
  if (e.target === document.getElementById('modal-overlay')) {
    document.getElementById('modal-overlay').classList.remove('active');
  }
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') document.getElementById('modal-overlay').classList.remove('active');
});

init();
</script>
</body>
</html>
"""


def build_page(rows: List[Dict[str, Any]], stats: Dict[str, Any], data_path: str) -> bytes:
    model = rows[0].get("model", "") if rows else ""
    meta = {
        "data_filename": os.path.basename(data_path),
        "model": model,
        # Mirror of JOIN_FIELDS so the JS meta-grid can iterate without having
        # to know each benchmark's keys. Each entry = [key, kind, label].
        "field_specs": [list(f) for f in JOIN_FIELDS],
    }

    def encode(obj):
        # Keep transcript markup inside its JSON string in the inline script.
        return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")

    inject = (
        "<script>"
        f"window.__DATA__ = {encode(rows)};"
        f"window.__STATS__ = {encode(stats)};"
        f"window.__META__ = {encode(meta)};"
        "</script>"
    )
    marker = "<!-- INJECT_DATA -->"
    if marker in HTML_PAGE:
        return HTML_PAGE.replace(marker, inject).encode("utf-8")
    return HTML_PAGE.replace("</body>", inject + "</body>").encode("utf-8")


def make_handler(rows: List[Dict[str, Any]],
                 stats: Dict[str, Any],
                 data_path: str):
    page_body = build_page(rows, stats, data_path)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    self._send(200, page_body, "text/html; charset=utf-8")
                elif path == "/health":
                    self._send(200, b'{"status":"ok"}', "application/json")
                else:
                    self._send(404, b"Not Found", "text/plain")
            except Exception as e:
                logger.exception("Request error")
                self._send(500, f"Server error: {e}".encode("utf-8"), "text/plain")

        def log_message(self, fmt, *args):
            logger.info("%s - %s", self.address_string(), fmt % args)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="Address to bind (default: loopback).")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--data", required=True, help="Path to a transcripts JSONL file.")
    ap.add_argument("--checkpoint", help="Matching checkpoint JSONL (auto-detected if omitted).")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data file not found: {args.data}")

    transcripts = load_transcripts(args.data)
    checkpoint_path = args.checkpoint or autodetect_checkpoint(args.data)
    checkpoint = load_checkpoint_index(checkpoint_path)

    rows = build_rows(transcripts, checkpoint)
    stats = compute_stats(rows)

    logger.info(f"Loaded {len(transcripts)} unique transcripts from {args.data}")
    if checkpoint:
        logger.info(f"Joined checkpoint metadata from {checkpoint_path} "
                    f"({len(checkpoint)} entries)")
    elif checkpoint_path:
        logger.warning(f"checkpoint sidecar found but unreadable: {checkpoint_path}")
    else:
        logger.info("No checkpoint sidecar — topic/level/duration breakdowns will be empty.")
    logger.info(f"  accuracy: {stats['correct']}/{stats['total']} = {stats['accuracy']:.4f}")
    logger.info(f"  no_pred: {stats['no_pred']}, errors: {stats['n_errors']}, "
                f"visual: {stats['called_visual']}, localize: {stats['called_localize']}, "
                f"ocr: {stats['called_ocr']}, audio: {stats['called_audio']}")

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(rows, stats, args.data),
    )
    logger.info(f"Listening on http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
