"""Shared benchmark preparation, grading and resumable evaluation loop."""

import argparse
import json
import logging
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from .benchmarks import load_benchmark_all
from .storage import raise_if_transient, retry_storage, write_text
from .memory import ClipIndex, ClipIndexMMLifelong, check_memory_shell
from .utils import (
    JsonlCheckpoint, require_api_key, index_to_letter, extract_final_letter, judge_answer,
    egolife_query_time_to_int, egolife_query_time_to_label,
    egolife_qt_to_int_robust, egolife_qt_to_label_robust,
    parse_egomemreason_query_time, parse_m3robot_timestamp, filter_markdown_by_cutoff,
    _line_end_int,
)

logger = logging.getLogger(__name__)

VIDEO_BENCHMARKS = ["videomme", "videoodyssey", "lvbench", "longvideobench",
                    "scalelong"]
EGO_BENCHMARKS = ["egolife", "egor1bench", "egomemreason", "mmlifelong",
                  "m3benchrobot"]


def compute_summary(ordered: List[Dict[str, Any]], model: str, mode_tag: str,
                    benchmark: str) -> Dict[str, Any]:
    """Compute accuracy breakdown by benchmark-specific categories."""
    n_total = len(ordered)
    n_correct = sum(1 for r in ordered if r.get("correct"))
    n_no_pred = sum(1 for r in ordered if not r.get("predicted_letter")
                    and not r.get("is_open_ended"))

    def _to_acc(d):
        return {k: {"correct": c, "total": n, "accuracy": round(c/n, 4) if n else 0.0}
                for k, (c, n) in sorted(d.items())}

    summary = {
        "model": model, "mode": mode_tag, "benchmark": benchmark,
        "n_total": n_total, "n_correct": n_correct, "n_no_pred": n_no_pred,
        "accuracy": round(n_correct / n_total, 4) if n_total else 0.0,
    }
    for mem in ("caption", "audio", "ocr", "visual", "localize"):
        summary[f"n_{mem}_questions"] = sum(
            1 for r in ordered if r.get(f"n_{mem}_calls", 0) > 0)

    def _breakdown(*keys: str) -> Dict[str, Dict[str, List[int]]]:
        acc: Dict[str, Dict[str, List[int]]] = {
            k: defaultdict(lambda: [0, 0]) for k in keys}
        for r in ordered:
            ok = bool(r.get("correct"))
            for k in keys:
                vals = r.get(k, "")
                # LVBench question_type is a list — count each label.
                if not isinstance(vals, list):
                    vals = [vals]
                for v in (vals or [""]):
                    acc[k][v][1] += 1
                    if ok:
                        acc[k][v][0] += 1
        return acc

    if benchmark == "videomme":
        b = _breakdown("task_type", "domain")
        summary["by_task_type"] = _to_acc(b["task_type"])
        summary["by_domain"] = _to_acc(b["domain"])
    elif benchmark == "videoodyssey":
        b = _breakdown("video_category", "question_type")
        summary["by_video_category"] = _to_acc(b["video_category"])
        summary["by_question_type"] = _to_acc(b["question_type"])
    elif benchmark == "lvbench":
        b = _breakdown("question_type", "video_type")
        summary["by_question_type"] = _to_acc(b["question_type"])
        summary["by_video_type"] = _to_acc(b["video_type"])
    elif benchmark == "scalelong":
        b = _breakdown("question_type", "granularity")
        summary["by_question_type"] = _to_acc(b["question_type"])
        summary["by_granularity"] = _to_acc(b["granularity"])
    elif benchmark == "longvideobench":
        b = _breakdown("topic_category", "question_category", "level")
        summary["by_topic_category"] = _to_acc(b["topic_category"])
        summary["by_question_category"] = _to_acc(b["question_category"])
        summary["by_level"] = _to_acc(b["level"])
    else:
        # Ego benchmarks: single per-type breakdown.
        type_key = ("type" if benchmark in ("egolife", "egor1bench", "m3benchrobot")
                    else "question_type")
        b = _breakdown(type_key)
        summary["by_type"] = _to_acc(b[type_key])

    return summary


# ============================================================
# Row preparation
# ============================================================
#
# Every benchmark branch normalizes its rows so the common eval loop only
# sees:
#   _memory_files : {"caption": Path, "audio": Path?, "ocr": Path?}
#                   (per-question resolved; ego benchmarks point at
#                   query-time-cutoff views)
#   _visual       : None | ("clips", video_dir) | ("egolife", ClipIndex)
#                   | ("mmlifelong", ClipIndexMMLifelong)
#   _identity     : video uid (standard) or wearer identity (ego)
#   _cutoff_label : "" for standard benchmarks
#   is_open_ended : True for mmlifelong and m3benchrobot


def _resolve_per_identity_caption_json(
    ident: str, cj_root: Optional[Path], cache_dir: Path,
) -> Optional[Path]:
    """Per-identity caption-JSON lookup, in priority order:
      1. <caption-json-root>/<identity>/<identity>_30sec.json
      2. <caption-json-root>/<identity>/captions/<identity>_30sec.json
      3. <cache-dir>/<identity>_30sec.json
    """
    candidates: List[Path] = []
    if cj_root is not None:
        candidates.append(cj_root / ident / f"{ident}_30sec.json")
        candidates.append(cj_root / ident / "captions" / f"{ident}_30sec.json")
    candidates.append(cache_dir / f"{ident}_30sec.json")
    for c in candidates:
        if c.exists():
            return c
    return None


def _build_per_identity_clip_indices(
    identities: List[str], args, cache_dir: Path, benchmark: str,
) -> Dict[str, ClipIndex]:
    """One ClipIndex per identity (egor1bench / egomemreason).

    ClipIndex itself is identity-blind (keyed only by (DAY, HHMMSS)), so a
    single index across identities would cause key collisions and return the
    wrong clips. Identities whose caption JSON is missing warn + fall back to
    caption-only instead of aborting.
    """
    clip_indices: Dict[str, ClipIndex] = {}
    if not (args.clip_root and not args.no_visual):
        if args.no_visual:
            logger.info(f"{benchmark}: visual memory disabled via --no-visual")
        return clip_indices

    clip_root_p = Path(args.clip_root).resolve()
    if not clip_root_p.is_dir():
        logger.error(f"--clip-root not a directory: {clip_root_p}")
        sys.exit(1)
    if args.caption_json:
        logger.warning(
            f"{benchmark}: --caption-json is ignored; per-identity JSONs are "
            "auto-resolved (use --caption-json-root or place them at "
            "<cache-dir>/<identity>_30sec.json)."
        )
    cj_root = (Path(args.caption_json_root).resolve()
               if args.caption_json_root else None)

    for ident in identities:
        cj_path = _resolve_per_identity_caption_json(ident, cj_root, cache_dir)
        if cj_path is None:
            logger.warning(
                f"identity {ident}: caption JSON not found; "
                f"visual memory disabled for this identity."
            )
            continue
        try:
            clip_indices[ident] = ClipIndex(cj_path, clip_root_p)
        except Exception as e:
            raise_if_transient(e)
            logger.warning(
                f"identity {ident}: failed to build ClipIndex from {cj_path}: {e}"
            )
    logger.info(
        f"{benchmark}: built {len(clip_indices)} / {len(identities)} "
        f"per-identity ClipIndex(es)"
    )
    return clip_indices


def _resolve_per_identity_audio(
    identities: List[str], args, benchmark: str,
) -> Dict[str, Path]:
    """Per-identity audio markdowns (egor1bench / egomemreason). Missing files
    warn + skip (that identity falls back to caption-only)."""
    audio_md_paths: Dict[str, Path] = {}
    if args.audio_cache_dir and not args.no_audio:
        audio_cache_dir = Path(args.audio_cache_dir).resolve()
        if not audio_cache_dir.is_dir():
            logger.error(f"--audio-cache-dir not a directory: {audio_cache_dir}")
            sys.exit(1)
        for ident in identities:
            p = audio_cache_dir / args.audio_md_pattern.format(identity=ident)
            if p.exists():
                audio_md_paths[ident] = p
            else:
                logger.warning(
                    f"identity {ident}: audio markdown not found at {p}; "
                    f"audio memory disabled for this identity."
                )
        logger.info(
            f"{benchmark}: resolved {len(audio_md_paths)} / {len(identities)} "
            f"per-identity audio markdowns"
        )
    elif args.no_audio:
        logger.info(f"{benchmark}: audio memory disabled via --no-audio")
    return audio_md_paths


def _refresh_view(source: Path, view: Path, cutoff: int, label: str) -> None:
    if not view.exists() or view.stat().st_mtime_ns < source.stat().st_mtime_ns:
        filter_markdown_by_cutoff(source, view, cutoff, label)


def _materialize_ego_views(
    rows: List[Dict[str, Any]],
    views_root: Optional[Path],
    md_paths: Dict[str, Path],
    audio_md_paths: Dict[str, Path],
    row_key_fn,
) -> None:
    """Materialize (identity, cutoff) caption/audio views and attach
    _memory_files / _cutoff_label to each row.

    `row_key_fn(row) -> (identity, cutoff_int, cutoff_label)`.
    """
    if views_root is None:
        # Validation needs only the original files and cutoff times.
        for row in rows:
            ident, cutoff, label = row_key_fn(row)
            row["_memory_files"] = {"caption": md_paths[ident]}
            if ident in audio_md_paths:
                row["_memory_files"]["audio"] = audio_md_paths[ident]
            row.update(_cutoff_label=label, _cutoff_int=cutoff, _identity=ident)
        return
    unique_views: Dict[Tuple[str, int], str] = {}
    for row in rows:
        ident, cint, label = row_key_fn(row)
        unique_views.setdefault((ident, cint), label)

    logger.info(f"Materializing {len(unique_views)} (identity, cutoff) views...")
    view_paths: Dict[Tuple[str, int], Dict[str, Path]] = {}
    for (ident, cint), label in tqdm(unique_views.items(), desc="filtering"):
        view_dir = views_root / ident / f"cut_{cint}"
        view_dir.mkdir(parents=True, exist_ok=True)
        mem: Dict[str, Path] = {}
        view_md = view_dir / "caption_memory.md"
        _refresh_view(md_paths[ident], view_md, cint, label)
        mem["caption"] = view_md
        if ident in audio_md_paths:
            audio_view_md = view_dir / "audio_memory.md"
            _refresh_view(audio_md_paths[ident], audio_view_md, cint, label)
            mem["audio"] = audio_view_md
        view_paths[(ident, cint)] = mem

    for row in rows:
        ident, cint, label = row_key_fn(row)
        row["_memory_files"] = view_paths[(ident, cint)]
        row["_cutoff_label"] = label
        row["_cutoff_int"] = cint
        row["_identity"] = ident


# ============================================================
# Main
# ============================================================


@retry_storage
def _rotate(path, backup):
    if path.exists():
        path.rename(backup)


def _memory_identifier(value):
    """A video or subject ID supplies one filename component in the memory layout."""
    name = str(value)
    if not name or name in (".", "..") or any(char in name for char in ("/", "\\", "\x00")):
        raise ValueError("Video and subject identifiers must be single filename components.")
    return name


@retry_storage
def _prepare_rows(args, provider, load_rows, out_dir, data_path):
    if provider == "Qwen" and args.benchmark in ("egolife", "egor1bench", "egomemreason", "mmlifelong"):
        args.clip_root = args.clip_root or args.video_dir
    def questions(benchmark, data_path, **options):
        rows = load_rows(benchmark, data_path, **options)
        for row in rows:
            row["video_uid"] = _memory_identifier(row["video_uid"])
        return rows

    benchmark = args.benchmark
    is_ego = benchmark in EGO_BENCHMARKS
    if not args.check_inputs:
        out_dir.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        logger.error(f"--data not found: {data_path}")
        sys.exit(1)

    def run_names(prefix, parts, caption_only=False):
        mode = "caption_only" if caption_only and len(parts) == 1 else "_".join(parts)
        suffix = ""
        if provider == "Gemini" and args.thinking_level:
            suffix = f"_think_{args.thinking_level}"
        elif provider == "GPT" and args.reasoning_effort:
            suffix = f"_effort_{args.reasoning_effort}"
        elif provider == "Qwen":
            mode = "_".join(parts) + "_grep"
            if args.enable_compaction:
                mode += "_compact"
            if args.enable_thinking is not None:
                mode += "_think" if args.enable_thinking else "_nothink"
            if args.visual_fps is not None:
                mode += f"_fps{args.visual_fps:g}"
            if args.visual_max_pixels is not None:
                mode += f"_vp{args.visual_max_pixels}"
            if args.tool_mode != "native":
                mode += f"_{args.tool_mode}"
        tag = f"{prefix}_{args.model.replace('/', '_')}_{mode}_max_iters_{args.max_iters}{suffix}"
        return mode, tag

    # ------------------------------------------------------------------
    # Row preparation per benchmark family
    # ------------------------------------------------------------------
    enable_localize = False

    if not is_ego:
        # ---- Standard long-video benchmarks ----
        if not args.captions_dir:
            logger.error(f"--captions-dir required for {benchmark}")
            sys.exit(1)
        captions_dir = Path(args.captions_dir).resolve()
        if not captions_dir.is_dir():
            logger.error(f"--captions-dir not a directory: {captions_dir}")
            sys.exit(1)

        video_dir: Optional[Path] = None
        if args.video_dir and not args.no_visual:
            video_dir = Path(args.video_dir).resolve()
            if not video_dir.is_dir():
                logger.error(f"--video-dir not a directory: {video_dir}")
                sys.exit(1)
        ocr_dir: Optional[Path] = None
        if args.ocr_dir and not args.no_ocr:
            ocr_dir = Path(args.ocr_dir).resolve()
            if not ocr_dir.is_dir():
                logger.error(f"--ocr-dir not a directory: {ocr_dir}")
                sys.exit(1)
        audio_dir: Optional[Path] = None
        if args.audio_dir and not args.no_audio:
            audio_dir = Path(args.audio_dir).resolve()
            if not audio_dir.is_dir():
                logger.error(f"--audio-dir not a directory: {audio_dir}")
                sys.exit(1)

        rows = questions(benchmark, data_path, limit=args.limit)

        # Filter to available captions
        available = {f.name.removesuffix(args.caption_suffix)
                     for f in captions_dir.iterdir()
                     if f.name.endswith(args.caption_suffix)}
        original_count = len(rows)
        rows = [r for r in rows if r["video_uid"] in available]
        if len(rows) < original_count:
            if args.check_inputs:
                raise ValueError(f"{original_count - len(rows)} questions have no caption file.")
            logger.info(f"Filtered to {len(rows)} rows "
                        f"(dropped {original_count - len(rows)} without captions)")
        if args.video_filter:
            wanted = {x.strip() for x in args.video_filter.split(",") if x.strip()}
            rows = [r for r in rows if r["video_uid"] in wanted]
            logger.info(f"Video filter: {len(rows)} rows")

        # Resolve memory files / visual source once per video uid (existence
        # checks hit the network filesystem — don't repeat them per question).
        mem_by_uid: Dict[str, Dict[str, Path]] = {}
        visual_by_uid: Dict[str, Optional[Tuple[str, Any]]] = {}
        for uid in sorted({r["video_uid"] for r in rows}):
            mem: Dict[str, Path] = {"caption": captions_dir / f"{uid}{args.caption_suffix}"}
            if audio_dir is not None:
                p = audio_dir / f"{uid}_audio.md"
                if p.exists():
                    mem["audio"] = p
            if ocr_dir is not None:
                p = ocr_dir / f"{uid}_ocr.md"
                if p.exists():
                    mem["ocr"] = p
            mem_by_uid[uid] = mem
            visual_by_uid[uid] = (
                ("clips", video_dir)
                if video_dir is not None and (video_dir / uid).is_dir()
                else None
            )

        enable_localize = bool(video_dir) and not args.no_localize
        for row in rows:
            uid = row["video_uid"]
            row["_memory_files"] = mem_by_uid[uid]
            row["_visual"] = visual_by_uid[uid]
            row["_identity"] = uid
            row["_cutoff_label"] = ""
            row["is_open_ended"] = False

        mode_parts = ["caption"]
        if audio_dir:
            mode_parts.append("audio")
        if ocr_dir:
            mode_parts.append("ocr")
        if video_dir:
            mode_parts.append("visual")
            if enable_localize:
                mode_parts.append("localize")
        mode_tag, tag = run_names(benchmark, mode_parts)

    elif benchmark == "egolife":
        rows = questions("egolife", data_path, limit=args.limit)
        subject = args.subject
        subject_file = data_path.with_name("subject.txt")
        if not subject and data_path.name == "annotations.json" and subject_file.is_file():
            subject = subject_file.read_text(encoding="utf-8").strip()
        if not subject:
            stem = data_path.stem
            subject = stem[len("egolifeqa_"):] if stem.lower().startswith("egolifeqa_") else stem
        subject = _memory_identifier(subject)
        if not args.caption_file:
            logger.error("--caption-file required for egolife")
            sys.exit(1)
        md_path = Path(args.caption_file).resolve()

        audio_md_path: Optional[Path] = None
        if args.audio_file and not args.no_audio:
            audio_md_path = Path(args.audio_file).resolve()
            if not audio_md_path.exists():
                logger.error(f"--audio-file not found: {audio_md_path}")
                sys.exit(1)

        clip_index: Optional[ClipIndex] = None
        if args.caption_json and args.clip_root and not args.no_visual:
            clip_index = ClipIndex(
                Path(args.caption_json).resolve(),
                Path(args.clip_root).resolve(),
            )

        mode_parts = ["caption"]
        if audio_md_path:
            mode_parts.append("audio")
        if clip_index:
            mode_parts.append("visual")
            enable_localize = not args.no_localize
            if enable_localize:
                mode_parts.append("localize")
        mode_tag, tag = run_names(f"egolife_{subject}", mode_parts, caption_only=True)
        views_root = None if args.check_inputs else out_dir / f"{tag}.views"

        def _egolife_key(row):
            qt = row.get("query_time", {})
            cint = egolife_query_time_to_int(qt.get("date", "DAY1"), qt.get("time", "0"))
            label = egolife_query_time_to_label(qt.get("date", "DAY1"), qt.get("time", "0"))
            return subject, cint, label

        _materialize_ego_views(
            rows, views_root, {subject: md_path},
            {subject: audio_md_path} if audio_md_path else {},
            _egolife_key,
        )
        for row in rows:
            row["_visual"] = ("egolife", clip_index) if clip_index else None
            row["is_open_ended"] = False

    elif benchmark in ("egor1bench", "egomemreason"):
        if benchmark == "egor1bench":
            rows = questions("egor1bench", data_path, limit=args.limit,
                                      splits=args.splits,
                                      identity_filter=args.identity_filter)
        else:
            rows = questions("egomemreason", data_path, limit=args.limit,
                                      identity_filter=args.identity_filter)
        if not args.cache_dir:
            logger.error(f"--cache-dir required for {benchmark}")
            sys.exit(1)
        cache_dir = Path(args.cache_dir).resolve()

        identities = sorted({row["video_uid"] for row in rows})
        md_paths: Dict[str, Path] = {}
        for ident in identities:
            p = cache_dir / args.md_pattern.format(identity=ident)
            if not p.exists():
                logger.error(f"Missing caption for {ident}: {p}")
                sys.exit(1)
            md_paths[ident] = p

        audio_md_paths = _resolve_per_identity_audio(identities, args, benchmark)
        clip_indices = _build_per_identity_clip_indices(
            identities, args, cache_dir, benchmark)

        mode_parts = ["caption"]
        if audio_md_paths:
            mode_parts.append("audio")
        if clip_indices:
            mode_parts.append("visual")
        mode_tag, tag = run_names(benchmark, mode_parts, caption_only=True)
        views_root = None if args.check_inputs else out_dir / f"{tag}.views"

        if benchmark == "egor1bench":
            def _ego_key(row):
                qt = row.get("query_time", {})
                cint = egolife_qt_to_int_robust(qt.get("date", "DAY1"), qt.get("time", "0"))
                label = egolife_qt_to_label_robust(qt.get("date", "DAY1"), qt.get("time", "0"))
                return row["video_uid"], cint, label
        else:
            def _ego_key(row):
                cint, label = parse_egomemreason_query_time(row["query_time_raw"])
                return row["video_uid"], cint, label

        _materialize_ego_views(rows, views_root, md_paths, audio_md_paths, _ego_key)
        for row in rows:
            ci = clip_indices.get(row["video_uid"])
            row["_visual"] = ("egolife", ci) if ci else None
            row["is_open_ended"] = False

    elif benchmark == "m3benchrobot":
        rows = questions("m3benchrobot", data_path, limit=args.limit)
        if not args.captions_dir:
            logger.error("--captions-dir required for m3benchrobot "
                         "(per-video <uid>_30sec.md caption markdowns)")
            sys.exit(1)
        captions_dir = Path(args.captions_dir).resolve()
        if not captions_dir.is_dir():
            logger.error(f"--captions-dir not a directory: {captions_dir}")
            sys.exit(1)

        video_dir = None
        if args.video_dir and not args.no_visual:
            video_dir = Path(args.video_dir).resolve()
            if not video_dir.is_dir():
                logger.error(f"--video-dir not a directory: {video_dir}")
                sys.exit(1)
        audio_dir = None
        if args.audio_dir and not args.no_audio:
            audio_dir = Path(args.audio_dir).resolve()
            if not audio_dir.is_dir():
                logger.error(f"--audio-dir not a directory: {audio_dir}")
                sys.exit(1)

        available = {f.name.removesuffix(args.caption_suffix)
                     for f in captions_dir.iterdir()
                     if f.name.endswith(args.caption_suffix)}
        original_count = len(rows)
        rows = [r for r in rows if r["video_uid"] in available]
        if len(rows) < original_count:
            if args.check_inputs:
                raise ValueError(f"{original_count - len(rows)} questions have no caption file.")
            logger.info(f"Filtered to {len(rows)} rows "
                        f"(dropped {original_count - len(rows)} without captions)")
        if args.video_filter:
            wanted = {x.strip() for x in args.video_filter.split(",") if x.strip()}
            rows = [r for r in rows if r["video_uid"] in wanted]
            logger.info(f"Video filter: {len(rows)} rows")

        identities = sorted({r["video_uid"] for r in rows})
        md_paths = {uid: captions_dir / f"{uid}{args.caption_suffix}"
                    for uid in identities}
        audio_md_paths: Dict[str, Path] = {}
        if audio_dir is not None:
            for uid in identities:
                p = audio_dir / f"{uid}_audio.md"
                if p.exists():
                    audio_md_paths[uid] = p
            logger.info(f"m3benchrobot: resolved {len(audio_md_paths)} / "
                        f"{len(identities)} per-video audio markdowns")
        visual_by_uid = {
            uid: (("clips", video_dir)
                  if video_dir is not None and (video_dir / uid).is_dir()
                  else None)
            for uid in identities
        }

        mode_parts = ["caption"]
        if audio_md_paths:
            mode_parts.append("audio")
        if video_dir is not None:
            mode_parts.append("visual")
            enable_localize = not args.no_localize
            if enable_localize:
                mode_parts.append("localize")
        mode_tag, tag = run_names("m3benchrobot", mode_parts, caption_only=True)
        views_root = None if args.check_inputs else out_dir / f"{tag}.views"

        def _robot_key(row):
            cint, label, _sec = parse_m3robot_timestamp(row["timestamp"])
            return row["video_uid"], cint, label

        _materialize_ego_views(rows, views_root, md_paths, audio_md_paths,
                               _robot_key)
        for row in rows:
            row["_visual"] = visual_by_uid[row["video_uid"]]
            row["is_open_ended"] = True

    elif benchmark == "mmlifelong":
        rows = questions("mmlifelong", data_path, limit=args.limit)
        if not args.caption_file:
            logger.error("--caption-file required for mmlifelong")
            sys.exit(1)
        md_file = Path(args.caption_file).resolve()
        if not md_file.exists():
            logger.error(f"Caption file not found: {md_file}")
            sys.exit(1)

        mm_clip_index: Optional[ClipIndexMMLifelong] = None
        if args.clip_root and not args.no_visual:
            clip_root_p = Path(args.clip_root).resolve()
            if not clip_root_p.is_dir():
                logger.error(f"--clip-root not a directory: {clip_root_p}")
                sys.exit(1)
            mm_clip_index = ClipIndexMMLifelong(clip_root_p)

        mm_audio_md: Optional[Path] = None
        if args.audio_file and not args.no_audio:
            mm_audio_md = Path(args.audio_file).resolve()
            if not mm_audio_md.exists():
                logger.error(f"--audio-file not found: {mm_audio_md}")
                sys.exit(1)

        mode_parts = ["caption"]
        if mm_audio_md:
            mode_parts.append("audio")
        if mm_clip_index:
            mode_parts.append("visual")
        mode_tag, tag = run_names("mmlifelong", mode_parts, caption_only=True)

        mm_mem_files: Dict[str, Path] = {"caption": md_file}
        if mm_audio_md:
            mm_mem_files["audio"] = mm_audio_md
        for row in rows:
            row["_memory_files"] = dict(mm_mem_files)
            row["_cutoff_label"] = ""
            row["_identity"] = "mmlifelong"
            row["_visual"] = ("mmlifelong", mm_clip_index) if mm_clip_index else None

    else:
        logger.error(f"Unknown benchmark: {benchmark}")
        sys.exit(1)

    logger.info(f"Total rows: {len(rows)}")
    return rows, mode_tag, tag, enable_localize


@retry_storage
def _check_inputs(rows, benchmark):
    """Count memory coverage without sending inputs or writing per-question views."""
    if not rows:
        raise ValueError(f"{benchmark} has no questions matching the supplied inputs.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate question IDs in {benchmark}.")
    earliest = {}
    coverage = defaultdict(int)
    timestamp = re.compile(r"^- (?:Day \d+\s+)?`\d{2,}:\d{2}:\d{2}-\d{2,}:\d{2}:\d{2}`")
    for row in rows:
        for kind, path in row["_memory_files"].items():
            if path not in earliest:
                with path.open(encoding="utf-8") as handle:
                    if "_cutoff_int" in row:
                        ends = (_line_end_int(line) for line in handle)
                        earliest[path] = min((end for end in ends if end is not None), default=None)
                    else:
                        earliest[path] = 0 if any(timestamp.match(line) for line in handle) else None
                if earliest[path] is None:
                    raise ValueError(f"No timestamped entries in {path.name}")
            if earliest[path] <= row.get("_cutoff_int", 0):
                coverage[kind] += 1
    print(f"{benchmark}: questions={len(rows)}, captions={coverage['caption']}, "
          f"audio={coverage['audio']}, OCR={coverage['ocr']}")


def run_evaluation(provider, run_question, *, load_rows=load_benchmark_all,
                   extract_letter=extract_final_letter):
    """Run one provider's tool-calling loop over normalized benchmark rows."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    for name in ("httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(
        description=f"VideoLedger evaluation with {provider}."
    )
    # Required
    ap.add_argument("--benchmark", required=True,
                    choices=VIDEO_BENCHMARKS + EGO_BENCHMARKS,
                    help="Which benchmark to evaluate.")
    ap.add_argument("--data", required=True,
                    help="Path to benchmark data file/directory.")
    ap.add_argument("--output-dir", required=True,
                    help="Directory to write checkpoint + final json.")

    # Standard-family memory sources
    ap.add_argument("--captions-dir", default=None,
                    help="Directory with <video_uid><suffix> caption markdowns "
                         "(standard benchmarks).")
    ap.add_argument("--caption-suffix", default="_30sec.md",
                    help="Caption file suffix (default _30sec.md).")
    ap.add_argument("--video-dir", default=None,
                    help="Video clips dir (<dir>/<video_uid>/*.mp4). Enables visual memory.")
    ap.add_argument("--ocr-dir", default=None,
                    help="OCR markdown dir (<video_uid>_ocr.md). Enables OCR memory.")
    ap.add_argument("--audio-dir", default=None,
                    help="Audio markdown dir (<video_uid>_audio.md). Enables audio memory.")
    ap.add_argument("--video-filter", default=None,
                    help="Comma-separated video IDs to process (standard benchmarks).")

    # Ego-family memory sources
    ap.add_argument("--caption-file", default=None,
                    help="Single caption markdown file (egolife/mmlifelong).")
    ap.add_argument("--cache-dir", default=None,
                    help="Directory with per-identity markdowns (egor1bench/egomemreason).")
    ap.add_argument("--md-pattern", default="{identity}_30sec.md",
                    help="Pattern for per-identity markdown files in cache-dir.")
    ap.add_argument("--caption-json-root", default=None,
                    help="Root directory for per-identity caption JSONs used to "
                         "build per-identity ClipIndex (egor1bench/egomemreason visual).")
    ap.add_argument("--audio-file", default=None,
                    help="Audio transcript markdown file (egolife). Provides "
                         "speaker-attributed dialogue for person identification.")
    ap.add_argument("--audio-cache-dir", default=None,
                    help="Directory with per-identity audio markdowns "
                         "(egor1bench/egomemreason).")
    ap.add_argument("--audio-md-pattern", default="{identity}_audio.md",
                    help="Pattern for per-identity audio markdown files in audio-cache-dir.")
    ap.add_argument("--caption-json", default=None,
                    help="Path to 30sec caption JSON for clip index (egolife visual).")
    ap.add_argument("--clip-root", default=None,
                    help="Root directory for video clips (ego benchmarks visual).")
    ap.add_argument("--subject", default=None,
                    help="Subject tag for EgoLife (derived from filename if not given).")
    ap.add_argument("--splits", default="manual,gemini",
                    help="Comma-separated splits for egor1bench.")
    ap.add_argument("--identity-filter", default=None,
                    help="Comma-separated identities to keep (ego benchmarks).")

    # Model / eval params
    if provider == "Gemini":
        ap.add_argument("--model", default="gemini-3.5-flash")
        ap.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"])
    elif provider == "GPT":
        ap.add_argument("--model", default="gpt-5")
        ap.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"])
    else:
        from Qwen_evaluation.client import DEFAULT_MODEL
        from Qwen_evaluation.compaction import (
            DEFAULT_COMPACT_THRESHOLD_TOKENS, DEFAULT_COMPACT_KEEP_TOKENS,
            DEFAULT_COMPACT_SUMMARY_TOKENS,
        )
        ap.add_argument("--model", default=DEFAULT_MODEL)
        ap.add_argument("--base-url", help="Qwen OpenAI-compatible API root (overrides QWEN_BASE_URL).")
        ap.add_argument("--tool-mode", choices=["native", "openai", "hybrid"], default="native")
        ap.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None)
        ap.add_argument("--visual-fps", type=float)
        ap.add_argument("--visual-max-pixels", type=int)
        ap.add_argument("--enable-compaction", action=argparse.BooleanOptionalAction, default=True)
        ap.add_argument("--compact-threshold-tokens", type=int, default=DEFAULT_COMPACT_THRESHOLD_TOKENS)
        ap.add_argument("--compact-keep-tokens", type=int, default=DEFAULT_COMPACT_KEEP_TOKENS)
        ap.add_argument("--compact-summary-tokens", type=int, default=DEFAULT_COMPACT_SUMMARY_TOKENS)
    ap.add_argument("--judge-model", default="gpt-5",
                    help="Judge model for open-ended QA (mmlifelong, m3benchrobot).")
    ap.add_argument("--judge-max-tokens", type=int, default=4096,
                    help="Completion token budget for the judge call (default 4096). Raise "
                         "if the judge model spends its budget on reasoning "
                         "and returns empty (judge_score=None counts as wrong).")
    ap.add_argument("--num-workers", type=int, default=8 if provider == "Qwen" else 64,
                    help="Concurrent rows in flight.")
    ap.add_argument("--max-iters", type=int, default=10,
                    help="Max tool-calling rounds per question (default 10).")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="max_output_tokens per call (default 4096).")
    ap.add_argument("--temperature", type=float, default=None if provider == "GPT" else 0.0,
                    help="Sampling temperature for models that support it.")
    ap.add_argument("--check-inputs", action="store_true",
                    help="Report question and text memory coverage offline, then exit.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only the first N rows.")
    ap.add_argument("--force", action="store_true",
                    help="Ignore existing checkpoint.")

    # Disable flags
    ap.add_argument("--no-visual", action="store_true",
                    help="Disable visual memory.")
    ap.add_argument("--no-ocr", action="store_true",
                    help="Disable OCR memory even if --ocr-dir is given.")
    ap.add_argument("--no-audio", action="store_true",
                    help="Disable audio memory.")
    if provider == "Qwen":
        ap.set_defaults(no_localize=True)
    else:
        ap.add_argument("--no-localize", action="store_true",
                        help="Disable the fine-grained visual localization tool.")

    # Transcript saving
    ap.add_argument("--save-transcripts", action="store_true",
                    help="Save full conversation transcripts (one JSONL line per question).")
    ap.add_argument("--transcripts-path", default=None,
                    help="Path to a single JSONL file holding all transcripts. "
                         "Default: <output-dir>/<tag>_transcripts.jsonl.")

    args = ap.parse_args()
    benchmark = args.benchmark
    audio_has_speakers = benchmark in EGO_BENCHMARKS
    out_dir = retry_storage(Path(args.output_dir).resolve)()
    data_path = retry_storage(Path(args.data).resolve)()
    rows, mode_tag, tag, enable_localize = _prepare_rows(args, provider, load_rows, out_dir, data_path)
    if args.check_inputs:
        _check_inputs(rows, benchmark)
        return

    if provider == "Gemini":
        model_options = {"thinking_level": args.thinking_level}
    elif provider == "GPT":
        model_options = {"reasoning_effort": args.reasoning_effort}
    else:
        model_options = {key: getattr(args, key) for key in (
            "tool_mode", "enable_thinking", "visual_fps", "visual_max_pixels",
            "enable_compaction", "compact_threshold_tokens", "compact_keep_tokens",
            "compact_summary_tokens",
        )}

    # ------------------------------------------------------------------
    # Common eval loop
    # ------------------------------------------------------------------
    checkpoint_path = out_dir / f"{tag}.checkpoint.jsonl"
    final_path = out_dir / f"{tag}.json"
    summary_path = out_dir / f"{tag}.summary.json"

    transcripts_path: Optional[Path] = None
    if args.save_transcripts:
        if args.transcripts_path:
            transcripts_path = Path(args.transcripts_path).resolve()
        else:
            transcripts_path = out_dir / f"{tag}_transcripts.jsonl"
        retry_storage(transcripts_path.parent.mkdir)(parents=True, exist_ok=True)
        # Mirror the checkpoint backup behavior: on --force, rotate any
        # existing transcript file aside so a fresh JSONL is written.
        if args.force and retry_storage(transcripts_path.exists)():
            bak = transcripts_path.with_suffix(
                transcripts_path.suffix + f".bak.{int(time.time())}"
            )
            _rotate(transcripts_path, bak)
            logger.info(f"--force: moved old transcripts to {bak}")

    logger.info(f"benchmark:    {benchmark}")
    logger.info(f"data:         {data_path}")
    logger.info(f"model:        {args.model}")
    logger.info("Model options: %s", model_options)
    logger.info(f"mode:         {mode_tag}")
    logger.info(f"num-workers:  {args.num_workers}")
    logger.info(f"checkpoint:   {checkpoint_path}")
    if transcripts_path is not None:
        logger.info(f"transcripts:  {transcripts_path}")

    # Resume
    checkpoint = JsonlCheckpoint(checkpoint_path)
    done_ids: Set[str] = set()
    has_checkpoint = retry_storage(checkpoint_path.exists)()
    if not args.force and has_checkpoint:
        done_ids = checkpoint.load_done_ids()
        logger.info(f"resume: {len(done_ids)} done")
    elif args.force and has_checkpoint:
        bak = checkpoint_path.with_suffix(f".bak.{int(time.time())}")
        _rotate(checkpoint_path, bak)
        logger.info(f"--force: moved old checkpoint to {bak}")

    pending = [r for r in rows if r["id"] not in done_ids]
    logger.info(f"pending: {len(pending)} / {len(rows)}")

    if pending:
        try:
            if provider == "Gemini":
                require_api_key("GEMINI_API_KEY")
            elif provider == "GPT":
                require_api_key("OPENAI_API_KEY")
            if any(row.get("is_open_ended") for row in pending):
                require_api_key("OPENAI_API_KEY")
            check_memory_shell()
        except (ValueError, RuntimeError) as exc:
            ap.error(str(exc))

    # Live tqdm stats: acc + null count. "null" means "no usable prediction":
    #   * MCQ rows -> predicted_letter is None/empty
    #   * open-ended rows (mmlifelong) -> judge_score is None (model didn't
    #     answer, or grader failed) — a judge_score of 0 is a graded WRONG,
    #     not a null. Rows where the whole _wrap crashed carry neither field,
    #     so `.get(...)` returns None and they count as null.
    # Seed from any already-completed rows in the checkpoint so a resume run
    # starts with the right numbers.
    stats = {"done": 0, "correct": 0, "null_pred": 0}

    def _is_null(r: Dict[str, Any]) -> bool:
        if r.get("is_open_ended") or "judge_score" in r or "gold_answer" in r:
            return r.get("judge_score") is None
        return r.get("predicted_letter") in (None, "")

    def saved_results():
        results = checkpoint.load_all()
        if provider == "Qwen":
            for record in results:
                if "evaluate" in record:
                    record["correct"] = bool(record.get("correct") or record["evaluate"])
        return results

    if done_ids:
        for r in saved_results():
            if str(r.get("ID")) not in done_ids:
                continue
            stats["done"] += 1
            if r.get("correct"):
                stats["correct"] += 1
            if _is_null(r):
                stats["null_pred"] += 1

    def _postfix() -> Dict[str, str]:
        n = stats["done"]
        acc = (stats["correct"] / n) if n else 0.0
        return {
            "acc": f"{stats['correct']}/{n} ({acc:.1%})",
            "null": str(stats["null_pred"]),
        }

    def _record(result: Dict[str, Any]) -> None:
        stats["done"] += 1
        if result.get("correct"):
            stats["correct"] += 1
        if _is_null(result):
            stats["null_pred"] += 1

    # Log seeded stats up-front so a resume run shows acc/null before the
    # first new result lands under high concurrency.
    if stats["done"]:
        seed_pf = _postfix()
        logger.info(f"resume stats: acc={seed_pf['acc']} | null={seed_pf['null']}")

    def _wrap(row):
        try:
            qid = row["id"]
            question = row["question"]
            choices = row["choices"]
            gold_letter = row.get("gold_letter", "")
            is_open_ended = row.get("is_open_ended", False)
            identity = row["_identity"]
            memory_files: Dict[str, Path] = row["_memory_files"]
            visual = row["_visual"]
            metadata = row.get("metadata", {})

            if not retry_storage(memory_files["caption"].exists)():
                return {
                    "ID": qid, "video_uid": identity, "question": question,
                    "choices": choices, "gold_letter": gold_letter,
                    **metadata,
                    "response": None, "predicted_letter": None, "correct": False,
                    "error": "Caption memory file not found",
                }

            valid_letters = "".join(index_to_letter(i) for i in range(len(choices)))
            has_localize = bool(
                enable_localize and visual is not None
                and visual[0] in ("clips", "egolife"))

            t0 = time.time()
            options = model_options.copy()
            if provider == "Qwen":
                options["base_url"] = args.base_url
            else:
                options["has_localize"] = has_localize
            answer = run_question(
                qid=qid, question=question, choices=choices,
                memory_files=memory_files, identity=identity,
                benchmark=benchmark, model=args.model,
                max_iters=args.max_iters, max_tokens=args.max_tokens,
                temperature=args.temperature, visual=visual,
                is_open_ended=is_open_ended,
                cutoff_label=row["_cutoff_label"], gold_letter=gold_letter,
                cutoff_int=row.get("_cutoff_int"),
                transcripts_path=transcripts_path,
                audio_has_speakers=audio_has_speakers,
                **options,
            )
            if provider == "Qwen":
                response_text, n_iters, call_counts, compaction_count = answer
            else:
                response_text, n_iters, call_counts = answer
            elapsed = time.time() - t0

            # Grade
            if is_open_ended:
                gold_answer = row.get("gold_answer", "")
                judge_score = None
                if response_text and gold_answer:
                    judge_score = judge_answer(question, gold_answer, response_text,
                                               model=args.judge_model,
                                               max_tokens=args.judge_max_tokens)
                is_correct = (judge_score == 1) if judge_score is not None else False
                predicted_letter = None
            else:
                predicted_letter = extract_letter(response_text or "", valid_letters)
                is_correct = (predicted_letter == gold_letter) if predicted_letter else False
                judge_score = None

            result = {
                "ID": qid, "video_uid": identity, "question": question,
                **metadata,
                "response": response_text,
                "predicted_letter": predicted_letter,
                "correct": is_correct,
                "n_iters": n_iters,
                **{f"n_{k}_calls": v for k, v in call_counts.items()},
                "elapsed_s": round(elapsed, 3), "model": args.model,
            }
            if provider == "Qwen":
                result.update(compaction_count=compaction_count, cutoff_label=row["_cutoff_label"],
                              choices=choices, gold_letter=gold_letter)
                if is_open_ended:
                    result["judge_model"] = args.judge_model
            if is_open_ended:
                result["is_open_ended"] = True
                result["gold_answer"] = row.get("gold_answer", "")
                result["judge_score"] = judge_score
            else:
                result["choices"] = choices
                result["gold_letter"] = gold_letter
            return result

        except Exception as e:
            logger.error(f"id={row['id']}: {e}")
            return {"ID": row["id"], "predicted_letter": None,
                    "correct": False, "error": type(e).__name__}

    if pending:
        if args.num_workers <= 1:
            pbar = tqdm(pending, desc="eval", postfix=_postfix())
            for row in pbar:
                result = _wrap(row)
                checkpoint.append(result)
                _record(result)
                pbar.set_postfix(_postfix())
        else:
            with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
                futs = {pool.submit(_wrap, r): r for r in pending}
                pbar = tqdm(as_completed(futs), total=len(futs),
                            desc="eval", postfix=_postfix())
                for fut in pbar:
                    try:
                        result = fut.result()
                    except Exception as e:
                        row = futs[fut]
                        logger.error(f"id={row['id']} crashed: {e}")
                        result = {"ID": row["id"], "predicted_letter": None,
                                  "correct": False, "error": type(e).__name__}
                    checkpoint.append(result)
                    _record(result)
                    pbar.set_postfix(_postfix())

    # Final JSON
    all_results = saved_results()
    by_id = {str(r["ID"]): r for r in all_results if "ID" in r}
    ordered = [by_id[r["id"]] for r in rows if r["id"] in by_id]

    write_text(final_path, json.dumps(ordered, indent=2, ensure_ascii=False))

    # Summary stats
    summary = compute_summary(ordered, args.model, mode_tag, benchmark)
    summary.update(model_options)
    if provider == "Qwen":
        summary["n_error"] = sum(bool(row.get("error")) for row in ordered)
        if benchmark == "egomemreason":
            records = [
                {"example_id": row["ID"], "p_id": row.get("p_id", ""),
                 "identity": row.get("identity") or row.get("video_uid", ""),
                 "predicted_letter": row.get("predicted_letter")}
                for row in ordered
            ]
            write_text(out_dir / f"{tag}.submission.jsonl",
                       "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    write_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False))

    # Print
    logger.info("=" * 70)
    logger.info(f"Benchmark: {benchmark} | Model: {args.model} | Mode: {mode_tag}")
    logger.info(f"Total: {summary['n_total']} | Correct: {summary['n_correct']} | "
                f"Acc: {summary['accuracy']:.4f}")
    logger.info(f"No-pred: {summary['n_no_pred']} | "
                f"Caption: {summary['n_caption_questions']} | "
                f"Audio: {summary['n_audio_questions']} | "
                f"OCR: {summary['n_ocr_questions']} | "
                f"Visual: {summary['n_visual_questions']} | "
                f"Localize: {summary['n_localize_questions']}")

    for key in ["by_domain", "by_task_type", "by_video_category", "by_sub_category",
                "by_question_type", "by_video_type", "by_granularity",
                "by_topic_category", "by_question_category", "by_level", "by_type"]:
        if key in summary:
            logger.info(f"{key}:")
            for k, v in summary[key].items():
                logger.info(f"  {k:<30s} {v['correct']:>4d}/{v['total']:<4d} = {v['accuracy']:.4f}")

    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Final: {final_path}")
    logger.info(f"Summary: {summary_path}")
    logger.info("=" * 70)

