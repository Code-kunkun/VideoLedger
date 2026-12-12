#!/usr/bin/env python3
"""Normalize benchmark annotations for the VideoLedger evaluator."""

import re
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ============================================================
# Unified row format (output of all loaders):
#   {
#       "id": str,              # unique question ID
#       "video_uid": str,       # video identifier (used to find caption/clips)
#       "question": str,
#       "choices": List[str],   # plain text choices (ordered A, B, C, ...)
#       "gold_letter": str,     # correct answer letter ("A", "B", ...)
#       "metadata": Dict,       # benchmark-specific extra fields
#   }
# ============================================================


def _parse_videomme_options(options_raw) -> List[str]:
    """Parse Video-MME options from 'A. text' format to plain text list."""
    if hasattr(options_raw, "tolist"):
        options_raw = options_raw.tolist()
    if isinstance(options_raw, str):
        options_raw = [s.strip() for s in options_raw.split("\n") if s.strip()]

    choices = []
    for opt in options_raw:
        opt = str(opt).strip()
        # Remove "A. ", "B. ", etc. prefix
        m = re.match(r"^[A-Z]\.\s*(.+)", opt)
        if m:
            choices.append(m.group(1))
        else:
            choices.append(opt)
    return choices


def load_videomme(data_path: Path, limit: Optional[int] = None,
                  duration_filter: str = "long") -> List[Dict[str, Any]]:
    """Load Video-MME from parquet. Filters to specified duration (default 'long')."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas and pyarrow are required for Video-MME. "
                          "Install with: pip install pandas pyarrow")

    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df)} rows from Video-MME parquet")

    if duration_filter:
        df = df[df["duration"] == duration_filter].reset_index(drop=True)
        logger.info(f"Filtered to {len(df)} {duration_filter}-duration rows")

    rows = []
    for _, r in df.iterrows():
        choices = _parse_videomme_options(r["options"])
        rows.append({
            "id": str(r["question_id"]),
            "video_uid": str(r["videoID"]),
            "question": str(r["question"]),
            "choices": choices,
            "gold_letter": str(r["answer"]),
            "metadata": {
                "video_id": str(r.get("video_id", "")),
                "task_type": str(r.get("task_type", "")),
                "domain": str(r.get("domain", "")),
                "sub_category": str(r.get("sub_category", "")),
            },
        })

    if limit is not None:
        rows = rows[:limit]
    return rows


def load_videoodyssey(data_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load VideoOdyssey — nested format: video -> questions.
    Options are in 'A. text' format.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    logger.info(f"Loaded {len(raw_data)} videos from VideoOdyssey")

    rows = []
    for video in raw_data:
        video_id = video["video_id"]
        video_category = video.get("video_category", "")
        duration_minutes = video.get("duration_minutes", 0)

        for q in video["questions"]:
            # Options format: ["A. text", "B. text", ...]
            options_raw = q.get("options", [])
            choices = []
            for opt in options_raw:
                m = re.match(r"^[A-Z]\.\s*(.+)", str(opt).strip())
                choices.append(m.group(1) if m else str(opt).strip())

            question_type = q.get("question_type", [])
            if isinstance(question_type, list):
                question_type = ", ".join(question_type)

            rows.append({
                "id": str(q["question_id"]),
                "video_uid": video_id,
                "question": q["question"],
                "choices": choices,
                "gold_letter": q["answer"],
                "metadata": {
                    "video_category": video_category,
                    "duration_minutes": duration_minutes,
                    "question_type": question_type,
                },
            })

    if limit is not None:
        rows = rows[:limit]
    logger.info(f"Total questions: {len(rows)}")
    return rows


# ============================================================
# LVBench (parquet with question+choices in single text field)
# ============================================================

def _parse_lvbench_question(raw_question: str):
    """Parse LVBench question: split question text from (A)/(B)/(C)/(D) choices."""
    lines = raw_question.strip().split("\n")
    question_lines = []
    choices = []
    option_pattern = re.compile(r"^\(([A-Z])\)\s+(.+)$")
    for line in lines:
        m = option_pattern.match(line.strip())
        if m:
            choices.append(m.group(2).strip())
        else:
            question_lines.append(line)
    return "\n".join(question_lines).strip(), choices


def load_lvbench(data_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load LVBench from parquet. data_path should be the bench dir containing data/ subdir."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas and pyarrow are required for LVBench.")

    # data_path can be either the parquet file directly or the bench dir
    if data_path.suffix == ".parquet":
        parquet_path = data_path
    else:
        parquet_path = data_path / "data" / "train-00000-of-00001.parquet"

    if not parquet_path.exists():
        raise FileNotFoundError(f"LVBench parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    logger.info(f"Loaded {len(df)} rows from LVBench")

    rows = []
    for _, r in df.iterrows():
        raw_question = r["question"]
        question_text, choices = _parse_lvbench_question(raw_question)

        question_type = r.get("question_type", [])
        if hasattr(question_type, "tolist"):
            question_type = question_type.tolist()
        if isinstance(question_type, list):
            question_type_str = ", ".join(question_type)
        else:
            question_type_str = str(question_type)

        rows.append({
            "id": str(int(r["uid"])),
            "video_uid": str(r["key"]),
            "question": question_text,
            "choices": choices,
            "gold_letter": str(r["answer"]),
            "metadata": {
                "uid": int(r["uid"]),
                "key": str(r["key"]),
                "question_type": question_type if isinstance(question_type, list) else [question_type_str],
                "time_reference": str(r.get("time_reference", "")),
                "video_type": str(r.get("type", "")),
            },
        })

    if limit is not None:
        rows = rows[:limit]
    logger.info(f"LVBench: {len(rows)} rows")
    return rows


# ============================================================
# LongVideoBench (long-duration JSON; 5- or 4-way MCQ)
# ============================================================

def load_longvideobench(data_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load LongVideoBench long-duration validation set.

    Each item has keys:
      - id, video_id, question, candidates (list[str]), correct_choice (int index)
      - topic_category, question_category, level, duration, duration_group
      - video_path, subtitle_path, position, ...

    `correct_choice` is a 0-based index into `candidates`; we convert to a letter.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for item in raw:
        choices = list(item["candidates"])
        n_choices = len(choices)
        idx = int(item["correct_choice"])
        if not (0 <= idx < n_choices):
            logger.warning(f"LongVideoBench {item.get('id')}: correct_choice {idx} "
                           f"out of range for {n_choices} choices; skipping.")
            continue
        gold_letter = chr(ord("A") + idx)

        rows.append({
            "id": str(item["id"]),
            "video_uid": str(item["video_id"]),
            "question": item["question"],
            "choices": choices,
            "gold_letter": gold_letter,
            "metadata": {
                "topic_category": item.get("topic_category", ""),
                "question_category": item.get("question_category", ""),
                "level": item.get("level", ""),
                "duration": item.get("duration", 0),
                "duration_group": item.get("duration_group", 0),
                "video_path": item.get("video_path", ""),
                "subtitle_path": item.get("subtitle_path", ""),
            },
        })

    if limit is not None:
        rows = rows[:limit]
    logger.info(f"LongVideoBench: {len(rows)} rows")
    return rows


# ============================================================
# Dispatcher
# ============================================================

BENCHMARK_LOADERS = {
    "videomme": load_videomme,
    "videoodyssey": load_videoodyssey,
    "lvbench": load_lvbench,
    "longvideobench": load_longvideobench,
}


def load_benchmark(benchmark: str, data_path: Path,
                   limit: Optional[int] = None, **kwargs) -> List[Dict[str, Any]]:
    """Load benchmark data by name."""
    if benchmark not in BENCHMARK_LOADERS:
        raise ValueError(f"Unknown benchmark: {benchmark}. "
                         f"Available: {list(BENCHMARK_LOADERS.keys())}")
    return BENCHMARK_LOADERS[benchmark](data_path, limit=limit, **kwargs)


# ============================================================
# EgoLife (EgoLifeQA with query-time cutoffs)
# ============================================================

def load_egolife(data_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load EgoLifeQA_<subject>.json. Each row has ID, query_time, question, choice_a-d, answer."""
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if limit is not None:
        raw = raw[:limit]

    rows = []
    for item in raw:
        choices = []
        for key in ["choice_a", "choice_b", "choice_c", "choice_d"]:
            if key in item and item[key]:
                choices.append(item[key])

        qt = item.get("query_time", {})
        rows.append({
            "id": str(item["ID"]),
            "video_uid": "_identity_",  # placeholder; identity from filename
            "question": item["question"],
            "choices": choices,
            "gold_letter": item.get("answer", ""),
            "is_open_ended": False,
            "query_time": qt,
            "metadata": {
                "type": item.get("type", ""),
            },
        })
    return rows


# ============================================================
# Ego-R1-Bench (multi-identity, multi-split)
# ============================================================

_SPLIT_DIRS = {
    "manual": "manual-benchmark",
    "gemini": "gemini-benchmark",
}


def load_egor1bench(bench_dir: Path, limit: Optional[int] = None,
                    splits: Optional[str] = None,
                    identity_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load Ego-R1-Bench. bench_dir contains manual-benchmark/ and gemini-benchmark/."""
    if splits is None:
        splits = "manual,gemini"
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    ident_set: Optional[Set[str]] = None
    if identity_filter:
        ident_set = {x.strip() for x in identity_filter.split(",") if x.strip()}

    rows = []
    for split_tag in split_list:
        sub = _SPLIT_DIRS.get(split_tag)
        if sub is None:
            raise ValueError(f"Unknown split {split_tag!r}; expected one of {list(_SPLIT_DIRS)}")
        split_root = bench_dir / sub
        if not split_root.is_dir():
            raise FileNotFoundError(f"split dir not found: {split_root}")
        for jf in sorted(split_root.glob("*.json")):
            ident = jf.stem
            if ident_set and ident not in ident_set:
                continue
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                continue
            for r in data:
                choices = []
                for key in ["choice_a", "choice_b", "choice_c", "choice_d"]:
                    if key in r and r[key]:
                        choices.append(r[key])

                qt = r.get("query_time", {})
                row_key = f"{split_tag}/{ident}/{r['ID']}"
                rows.append({
                    "id": row_key,
                    "video_uid": ident,
                    "question": r["question"],
                    "choices": choices,
                    "gold_letter": r.get("answer", ""),
                    "is_open_ended": False,
                    "query_time": qt,
                    "metadata": {
                        "split": split_tag,
                        "identity": ident,
                        "type": r.get("type", ""),
                        "raw_id": r["ID"],
                    },
                })

    if limit is not None:
        rows = rows[:limit]
    logger.info(f"Ego-R1-Bench: loaded {len(rows)} rows")
    return rows


# ============================================================
# EgoMemReason (public benchmark)
# ============================================================

def load_egomemreason(data_path: Path, limit: Optional[int] = None,
                      identity_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load EgoMemReason annotations_public.jsonl."""
    ident_set: Optional[Set[str]] = None
    if identity_filter:
        ident_set = {x.strip() for x in identity_filter.split(",") if x.strip()}

    raw_rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            raw_rows.append(json.loads(ln))

    rows = []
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
            "gold_letter": "",  # public benchmark has no gold
            "is_open_ended": False,
            "query_time_raw": item["query_time"],  # "DAY7, 19:00:00"
            "metadata": {
                "p_id": item.get("p_id", ""),
                "identity": ident,
                "query_type": item.get("query_type", ""),
                "example_id": item["example_id"],
            },
        })

    if limit is not None:
        rows = rows[:limit]
    logger.info(f"EgoMemReason: loaded {len(rows)} rows")
    return rows


# ============================================================
# MM-Lifelong (open-ended QA with judge)
# ============================================================

def load_mmlifelong(data_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load MM-Lifelong val.json. Open-ended QA (no choices)."""
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if limit is not None:
        raw = raw[:limit]

    rows = []
    for item in raw:
        rows.append({
            "id": str(item["index"]),
            "video_uid": "mmlifelong",  # single global video
            "question": item["question"],
            "choices": [],  # open-ended
            "gold_letter": "",
            "gold_answer": item["answer"],
            "is_open_ended": True,
            "metadata": {
                "question_type": item.get("question_type", ""),
                "temporal_certificate": item.get("temporal_certificate", ""),
                "index": item["index"],
            },
        })
    logger.info(f"MM-Lifelong: loaded {len(rows)} rows")
    return rows




# ============================================================
# ScaleLong (4-way MCQ built from answer + 3 distractors)
# ============================================================

# The raw annotations carry label variants ("Counting Problems",
# "Casual Reasoning", "information inference", "Object Recognition") —
# normalize so summary breakdowns don't fragment.
_SCALELONG_QTYPE_CANON = {
    "counting problem": "Counting Problem",
    "counting problems": "Counting Problem",
    "objective recognition": "Objective Recognition",
    "object recognition": "Objective Recognition",
    "action understanding": "Action Understanding",
    "information summary": "Information Summary",
    "causal reasoning": "Causal Reasoning",
    "casual reasoning": "Causal Reasoning",
    "information inference": "Information Inference",
}


def load_scalelong(data_path: Path,
                   limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load ScaleLong questions.jsonl ({video_id: [qa, ...]} per line).

    The 4 options (answer + 3 distractors) are shuffled DETERMINISTICALLY
    per question using md5 of "<video_id>_<data_id>" as the seed.

    `granularity` (Video Clip / Shot / Event / Story) is the benchmark's
    temporal-scale axis; `answer_location` is the ground-truth evidence
    span, kept as metadata only.
    """
    import random
    import hashlib

    rows: List[Dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            for video_id, qas in json.loads(ln).items():
                for qa in qas:
                    qid = f"{video_id}_{qa['data_id']}"
                    answer = str(qa["answer"]).strip()
                    choices = [answer] + [str(x).strip()
                                          for x in qa.get("distractors", [])]
                    seed = int(hashlib.md5(qid.encode()).hexdigest(), 16)
                    random.Random(seed).shuffle(choices)
                    gold_letter = chr(ord("A") + choices.index(answer))

                    qtype_raw = str(qa.get("question_type", "")).strip()
                    qtype = _SCALELONG_QTYPE_CANON.get(qtype_raw.lower(),
                                                       qtype_raw)
                    rows.append({
                        "id": qid,
                        "video_uid": video_id,
                        "question": qa["question"],
                        "choices": choices,
                        "gold_letter": gold_letter,
                        "metadata": {
                            "question_type": qtype,
                            "granularity": qa.get("granularity", ""),
                            "answer_location": qa.get("answer_location", ""),
                            "data_id": qa.get("data_id"),
                        },
                    })
    if limit is not None:
        rows = rows[:limit]
    logger.info(f"ScaleLong: loaded {len(rows)} rows")
    return rows


# ============================================================
# M3-Bench-Robot (open-ended QA, per-question timestamp cutoff)
# ============================================================

def load_m3benchrobot(data_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load M3-Bench robot.json: {video_id: {qa_list: [...]}}.

    Each QA item: question, answer (free text), question_id, timestamp
    ("MM:SS" — the moment the question is asked; memories are cut off
    there), type (list of labels), before_clip (index of the last 30s clip
    fully ended at the timestamp — redundant with timestamp, kept as
    metadata for sanity checks).
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for video_uid, video in raw.items():
        for qa in video.get("qa_list", []):
            rows.append({
                "id": str(qa["question_id"]),
                "video_uid": video_uid,
                "question": qa["question"],
                "choices": [],  # open-ended
                "gold_letter": "",
                "gold_answer": qa["answer"],
                "is_open_ended": True,
                "timestamp": str(qa["timestamp"]),
                "metadata": {
                    "type": qa.get("type", []),
                    "before_clip": qa.get("before_clip"),
                },
            })

    if limit is not None:
        rows = rows[:limit]
    logger.info(f"M3-Bench-Robot: loaded {len(rows)} rows "
                f"from {len(raw)} videos")
    return rows


# ============================================================
# Updated Dispatcher
# ============================================================

BENCHMARK_LOADERS_ALL = {
    **BENCHMARK_LOADERS,
    "egolife": load_egolife,
    "egor1bench": load_egor1bench,
    "egomemreason": load_egomemreason,
    "mmlifelong": load_mmlifelong,
    "m3benchrobot": load_m3benchrobot,
    "scalelong": load_scalelong,
}


def load_benchmark_all(benchmark: str, data_path: Path,
                       limit: Optional[int] = None, **kwargs) -> List[Dict[str, Any]]:
    """Load benchmark data by name (all benchmarks including egocentric)."""
    if benchmark not in BENCHMARK_LOADERS_ALL:
        raise ValueError(f"Unknown benchmark: {benchmark}. "
                         f"Available: {list(BENCHMARK_LOADERS_ALL.keys())}")
    return BENCHMARK_LOADERS_ALL[benchmark](data_path, limit=limit, **kwargs)
