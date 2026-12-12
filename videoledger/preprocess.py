"""Build timestamped memories from clip outputs, subtitles and egocentric indices."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .storage import retry_storage, write_text

CLIP_NAME = re.compile(r"(.+)_clip_(\d+)$")
SRT_TIME = re.compile(r"^(\d+):(\d\d):(\d\d)[,.]\d+\s*-->")
SPEAKER = re.compile(r"^([A-Za-z][A-Za-z_ .'-]{0,30}):(?=\S)")


def hms(seconds):
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def flatten(text):
    return " ".join(text.split())


def clip_text(path, kind):
    raw = path.read_text(encoding="utf-8-sig")
    if kind == "ocr":
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if any(line.upper() == "NO_TEXT" for line in lines):
            return ""
        return "; ".join(dict.fromkeys(lines))
    if kind == "audio":
        if path.suffix == ".json":
            result = json.loads(raw)
            raw = result.get("transcription") or result.get("raw_output") or ""
        match = re.match(r"^(?:language\s+\S+<asr_text>|<\|[^|]+\|>)(.*)$", raw.strip(), re.S)
        if match:
            raw = match[1]
        return flatten(raw) or "(no speech)"
    return flatten(raw)


def subtitle_bins(path, seconds):
    """Assign each subtitle to the interval containing its start time."""
    bins = defaultdict(list)
    start = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        stamp = SRT_TIME.match(line)
        if stamp:
            hours, minutes, secs = map(int, stamp.groups())
            start = (hours * 3600 + minutes * 60 + secs) // seconds
        elif not line:
            start = None
        elif start is not None:
            text = re.sub(r"<[^>]+>", "", line)
            bins[start].append(SPEAKER.sub(r"\1: ", text))
    return {i: flatten(" ".join(lines)) for i, lines in bins.items()}


def timeline(uid, kind, bins, seconds, day=None):
    """Keep the original clip numbers, including gaps from failed clip extraction."""
    labels = {"captions": "Caption timeline", "ocr": "OCR memory",
              "audio": "Audio transcription timeline"}
    entries = []
    for number, text in sorted(bins.items()):
        if not text:
            continue
        start = number * seconds
        prefix = f"Day {day}  " if day is not None else ""
        entries.append(f"- {prefix}`{hms(start)}-{hms(start + seconds)}` — {text}")
    if day is not None:
        return entries
    header = [f"# {labels[kind]}: {uid}", "", f"- Total entries: **{len(entries)}**",
              f"- Clip duration: {seconds}s", "", "---", ""]
    return "\n".join(header + entries) + "\n"


@retry_storage
def collect_clip_files(source, extensions):
    groups = defaultdict(dict)
    files = [source] if source.is_file() else sorted(source.rglob("*"))
    for path in files:
        if path.suffix.lower() not in extensions or not path.is_file():
            continue
        match = CLIP_NAME.fullmatch(path.stem)
        if match is None:
            continue
        uid, number = match[1], int(match[2])
        if uid in (".", "..") or number in groups[uid]:
            raise ValueError(f"Invalid or duplicate clip identifier: {path.stem}")
        groups[uid][number] = path
    return groups


@retry_storage
def markdown(source, output_dir, kind, seconds=30, by_day=False):
    """Render a clip cache or SRT directory using the evaluator's file naming scheme."""
    if seconds <= 0:
        raise ValueError("Clip duration must be positive.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if kind == "srt":
        paths = [source] if source.is_file() else sorted(source.rglob("*.srt"))
        groups = {}
        for path in paths:
            if path.stem in groups:
                raise ValueError(f"Duplicate subtitle ID: {path.stem}")
            groups[path.stem] = path
        output_kind = "audio"
    else:
        extensions = (".json", ".txt") if kind == "audio" else (".txt",)
        groups = collect_clip_files(source, extensions)
        output_kind = kind
    if not groups:
        raise ValueError(f"No {kind} inputs found.")
    day_entries = []
    day_ids = set()
    for uid, group in sorted(groups.items(), key=lambda item: int(item[0]) if by_day else item[0]):
        if kind == "srt":
            bins = subtitle_bins(group, seconds)
        else:
            bins = {index: clip_text(path, kind) for index, path in group.items()}
        if by_day:
            day = int(uid)
            if day in day_ids:
                raise ValueError(f"Multiple files for day {day}")
            day_ids.add(day)
            day_entries.extend(timeline(uid, output_kind, bins, seconds, day))
        else:
            suffix = f"_{seconds}sec.md" if output_kind == "captions" else f"_{output_kind}.md"
            write_text(output_dir / (uid + suffix), timeline(uid, output_kind, bins, seconds))
    if by_day:
        header = [f"# MM-Lifelong {output_kind}", "", f"- Total entries: **{len(day_entries)}**",
                  f"- Clip duration: {seconds}s", "", "---", ""]
        write_text(output_dir / f"{output_kind}.md", "\n".join(header + day_entries) + "\n")
    return len(groups)


def ego_clock(value):
    digits = str(value).zfill(8)
    if len(digits) != 8 or not digits.isdigit():
        raise ValueError("Expected an HHMMSScc time value.")
    return f"{digits[:2]}:{digits[2:4]}:{digits[4:6]}"


@retry_storage
def ego_memory(source, output_dir, identity=None):
    """Render a chronological caption file and a minimal relative MP4 index."""
    if identity and (Path(identity).name != identity or identity in (".", "..")):
        raise ValueError("Identity must be a single filename component.")
    records = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty array of caption records.")
    entries, index = [], []
    for row in records:
        if not re.fullmatch(r"DAY\d+", row["date"], re.I):
            raise ValueError("Expected a DAY number in each caption record.")
    records.sort(key=lambda item: (int(item["date"][3:]), int(item["start_time"])))
    for row in records:
        path = Path(row["video_path"])
        if path.is_absolute() or ".." in path.parts or "\\" in str(path) or path.suffix.lower() != ".mp4":
            raise ValueError("Use MP4 paths relative to the clip root.")
        start = ego_clock(row["start_time"])
        end = ego_clock(row["end_time"])
        entries.append(f"- `{row['date'].upper()} {start}-{end}` — {flatten(row['text'])}")
        index.append({key: row[key] for key in ("date", "start_time", "end_time", "video_path")})
    caption = output_dir / "captions.md"
    clips = output_dir / "clip_index.json"
    if identity:
        caption = output_dir / "captions" / f"{identity}_30sec.md"
        clips = output_dir / "clip_indices" / identity / f"{identity}_30sec.json"
    for path in (caption, clips):
        path.parent.mkdir(parents=True, exist_ok=True)
    write_text(caption, "# Caption timeline\n\n" + "\n".join(entries) + "\n")
    write_text(clips, json.dumps(index, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    md = sub.add_parser("markdown", help="Build per-video or per-day timelines.")
    md.add_argument("--kind", choices=("captions", "audio", "ocr", "srt"), required=True)
    md.add_argument("--clip-duration", type=int, default=30)
    md.add_argument("--by-day", action="store_true", help="Merge numeric day IDs for MM-Lifelong.")
    ego = sub.add_parser("ego", help="Convert EgoLife caption JSON and build a clip index.")
    ego.add_argument("--identity", help="Write per-identity files for Ego-R1-Bench or EgoMemReason.")
    for command in (md, ego):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "ego":
        ego_memory(args.input, args.output_dir, args.identity)
    else:
        count = markdown(args.input, args.output_dir, args.kind, args.clip_duration, args.by_day)
        print(f"Built {args.kind} timelines for {count} video or day IDs.")


if __name__ == "__main__":
    main()

