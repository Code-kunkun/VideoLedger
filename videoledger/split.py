"""Split local videos into the 30-second clip layout used by VideoLedger."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .storage import TRANSIENT, retry_storage

CLIP_SECONDS = 30


@retry_storage
def collect_videos(source, output, videomme_parquet=None):
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir() and source.resolve() == output.resolve():
        raise ValueError("Use a separate output directory for clips.")
    paths = [source] if source.is_file() else sorted(source.rglob("*"))
    wanted = None
    if videomme_parquet:
        from .benchmarks import load_videomme
        wanted = {row["video_uid"] for row in load_videomme(videomme_parquet)}
    videos = {}
    for path in paths:
        if path.suffix.lower() != ".mp4" or not path.is_file():
            continue
        if path.is_relative_to(output) and source.is_dir():
            continue
        uid = path.stem
        if wanted is not None and uid not in wanted:
            continue
        if uid in ("", ".", "..") or uid in videos:
            raise ValueError(f"Invalid or duplicate video ID: {uid}")
        videos[uid] = path
    if not videos:
        raise ValueError("No matching MP4 videos found.")
    return list(videos.values())


@retry_storage
def split_video(video, output, audio_only=False, stream_copy=False):
    """Publish each complete clip directory atomically, so interruptions are resumable."""
    dest = output / video.stem
    ext = "wav" if audio_only else "mp4"
    marker = ".segments.json"
    stat = video.stat()
    settings = {"size": stat.st_size, "modified": stat.st_mtime_ns, "format": ext,
                "stream_copy": stream_copy, "seconds": CLIP_SECONDS}
    if dest.exists():
        if (dest / marker).is_file():
            previous = json.loads((dest / marker).read_text())
            count = previous.pop("count")
            if previous == settings and count and all(
                (dest / f"{video.stem}_clip_{i:03d}.{ext}").is_file() for i in range(count)
            ):
                return count
        raise FileExistsError(f"Incomplete or different clip set for {video.stem}. Choose a fresh output directory.")

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".split-") as tmp:
        folder = Path(tmp) / "segments"
        folder.mkdir()
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video)]
        if audio_only:
            command.extend(["-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1"])
        else:
            command.extend(["-map", "0:v:0", "-map", "0:a:0?"])
            if stream_copy:
                command.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
            else:
                command.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "23",
                                "-c:a", "aac", "-b:a", "128k", "-force_key_frames",
                                f"expr:gte(t,n_forced*{CLIP_SECONDS})"])
        # The segment muxer treats percent signs in filenames as format specifiers.
        pattern = video.stem.replace("%", "%%") + "_clip_%03d." + ext
        command.extend(["-f", "segment", "-segment_time", str(CLIP_SECONDS),
                        "-reset_timestamps", "1", "-segment_start_number", "0", pattern])
        result = subprocess.run(command, cwd=folder, capture_output=True, text=True)
        if result.returncode:
            for code in TRANSIENT:
                if os.strerror(code) in result.stderr:
                    raise OSError(code, os.strerror(code))
            raise RuntimeError(f"FFmpeg failed for {video.name}: {result.stderr.strip()[:300]}")
        files = list(folder.glob("*." + ext))
        if not files or any(path.stat().st_size == 0 for path in files):
            raise ValueError(f"Empty FFmpeg output for {video.name}")
        (folder / marker).write_text(json.dumps({**settings, "count": len(files)}))
        folder.rename(dest)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One MP4 or a directory of MP4 files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--videomme-parquet", type=Path, help="Select IDs in the Video-MME long split.")
    parser.add_argument("--num-workers", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audio-only", action="store_true", help="Extract 16 kHz mono WAV clips for ASR.")
    mode.add_argument("--stream-copy", action="store_true", help="Cut at nearby keyframes without re-encoding.")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg to split videos.")
    source = retry_storage(args.input.resolve)()
    output = retry_storage(args.output_dir.resolve)()
    videos = collect_videos(source, output, args.videomme_parquet)

    def process(video):
        return split_video(video, output, args.audio_only, args.stream_copy)

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        print(f"{sum(pool.map(process, videos))} clips across {len(videos)} videos.")


if __name__ == "__main__":
    main()

