"""Qwen annotation conventions for VideoOdyssey and EgoMemReason."""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from videoledger.benchmarks import load_benchmark_all

logger = logging.getLogger(__name__)


def load_videoodyssey(data_path: Path,
                      limit: Optional[int] = None) -> List[Dict[str, Any]]:
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows: List[Dict[str, Any]] = []
    for video in raw:
        video_id = str(video["video_id"])
        video_category = video.get("video_category", "")
        duration_minutes = video.get("duration_minutes", 0)

        for q in video.get("questions", []):
            choices: List[str] = []
            for opt in q.get("options", []):
                m = re.match(r"^[A-Z]\.\s*(.+)", str(opt).strip())
                choices.append(m.group(1).strip() if m else str(opt).strip())

            gold_letter = str(q.get("answer", "")).strip().upper()
            if (len(gold_letter) != 1 or
                    not ("A" <= gold_letter <= chr(ord("A") + len(choices) - 1))):
                logger.warning(
                    f"skipping qid={q.get('question_id')}: "
                    f"answer={gold_letter!r} out of range for {len(choices)} choices"
                )
                continue

            qtype_raw = q.get("question_type", [])
            question_type = (", ".join(str(t) for t in qtype_raw)
                             if isinstance(qtype_raw, list) else str(qtype_raw))

            rows.append({
                "id": str(q["question_id"]),
                "video_uid": video_id,
                "question": q["question"],
                "choices": choices,
                "gold_letter": gold_letter,
                "metadata": {
                    "video_category": video_category,
                    "duration_minutes": duration_minutes,
                    "question_type": question_type,
                    "audio_type": q.get("audio_type", ""),
                    "time_reference": q.get("time_reference", ""),
                },
            })

    if limit is not None:
        rows = rows[:limit]
    return rows


def load_egomemreason(data_path: Path,
                      limit: Optional[int] = None,
                      identity_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    ident_set: Optional[Set[str]] = None
    if identity_filter:
        ident_set = {x.strip() for x in identity_filter.split(",") if x.strip()}

    raw_rows: List[Dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            raw_rows.append(json.loads(ln))

    rows: List[Dict[str, Any]] = []
    for item in raw_rows:
        ident = item["identity"]
        if ident_set and ident not in ident_set:
            continue

        options = item.get("options", {})
        choices = [options[k] for k in sorted(options.keys())]

        rows.append({
            "id": str(item["example_id"]),
            "video_uid": ident,
            "question": item["question"],
            "choices": choices,
            "gold_letter": "",
            "is_open_ended": False,
            "query_time_raw": item["query_time"],
            "metadata": {
                "p_id": item.get("p_id", ""),
                "identity": ident,
                "query_type": item.get("query_type", ""),
                "example_id": item["example_id"],
                "raw_options": dict(options),
            },
        })

    if limit is not None:
        rows = rows[:limit]
    return rows


def load_benchmark(benchmark: str, data_path: Path, limit: Optional[int] = None, **kwargs):
    if benchmark == "videoodyssey":
        return load_videoodyssey(data_path, limit=limit)
    if benchmark == "egomemreason":
        return load_egomemreason(data_path, limit=limit, **kwargs)
    rows = load_benchmark_all(benchmark, data_path, limit=limit, **kwargs)
    for row in rows:
        row["gold_letter"] = str(row["gold_letter"]).strip().upper()
    return rows
