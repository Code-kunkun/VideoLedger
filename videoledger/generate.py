"""Generate caption, OCR or speech memories from local 30-second clips."""

import argparse
import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .preprocess import collect_clip_files, markdown
from .prompts import CAPTION, OCR, OCR_REQUEST, QWEN_CAPTION, QWEN_DETAILED
from .storage import retry_storage, write_text
from .utils import require_api_key

logger = logging.getLogger(__name__)
CAPTION_REQUEST = "Please provide a caption for this video segment."


def gemini_text(clip, kind, model):
    from google.genai import types
    from Gemini_evaluation.utils import get_client

    ocr = kind == "ocr"
    response = get_client().models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=[
            types.Part(inline_data=types.Blob(mime_type="video/mp4", data=clip)),
            types.Part(text=OCR_REQUEST if ocr else CAPTION_REQUEST),
        ])],
        config=types.GenerateContentConfig(
            system_instruction=OCR if ocr else CAPTION,
            temperature=0.0 if ocr else 1.0,
            max_output_tokens=2048 if ocr else 4096,
        ),
    )
    return response.text or ""


def qwen_text(clip, kind, model, base_url, detailed):
    from Qwen_evaluation.client import call_qwen_chat

    if kind == "audio":
        media = "data:audio/wav;base64," + base64.b64encode(clip).decode("ascii")
        messages = [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": media}}]}]
    else:
        media = "data:video/mp4;base64," + base64.b64encode(clip).decode("ascii")
        messages = [
            {"role": "system", "content": QWEN_DETAILED if detailed else QWEN_CAPTION},
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": media}},
                {"type": "text", "text": CAPTION_REQUEST},
            ]},
        ]
    response = call_qwen_chat(
        messages, model_name=model, base_url=base_url,
        temperature=0.7 if kind == "audio" else 0.0,
        max_tokens=4096 if kind == "audio" else 2048,
    )
    return response["content"] if response else ""


def generate_one(source, output, args):
    """Read once, call one model and retry storage independently of inference."""
    if retry_storage(output.is_file)() and retry_storage(output.stat)().st_size:
        return True
    clip = retry_storage(source.read_bytes)()
    try:
        if args.provider == "gemini":
            result = gemini_text(clip, args.kind, args.model)
        else:
            result = qwen_text(clip, args.kind, args.model, args.base_url, args.detailed)
    except Exception as exc:
        logger.error("Request failed for %s (%s)", source.name, type(exc).__name__)
        return False
    text = result.strip()
    if not text:
        logger.error("Empty response for %s", source.name)
        return False
    if args.kind == "audio":
        text = json.dumps({"audio_stem": source.stem, "transcription": text}, ensure_ascii=False)
    write_text(output, text + "\n")
    return True


@retry_storage
def prepare_cache(args):
    suffix = ".wav" if args.kind == "audio" else ".mp4"
    groups = collect_clip_files(args.input, (suffix,))
    if not groups:
        raise ValueError(f"No numbered {suffix} clips found.")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    settings = {"kind": args.kind, "provider": args.provider, "model": args.model,
                "detailed": args.detailed}
    config = args.cache_dir / ".settings.json"
    if config.exists():
        if json.loads(config.read_text()) != settings:
            raise ValueError("Use a separate cache directory for each model and memory configuration.")
    elif any(args.cache_dir.iterdir()):
        raise ValueError("Choose an empty generation cache or convert existing outputs with preprocess.")
    else:
        write_text(config, json.dumps(settings))
    jobs = []
    for uid, paths in groups.items():
        folder = args.cache_dir / uid
        folder.mkdir(exist_ok=True)
        for source in paths.values():
            ext = ".json" if args.kind == "audio" else ".txt"
            jobs.append((source, folder / (source.stem + ext)))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--kind", required=True, choices=("captions", "ocr", "audio"))
    parser.add_argument("--provider", choices=("gemini", "qwen"), required=True)
    parser.add_argument("--model", help="Model ID. For speech, select an audio-capable ASR endpoint.")
    parser.add_argument("--base-url", help="Override the Qwen server root.")
    parser.add_argument("--detailed", action="store_true", help="Use Qwen's detailed caption prompt.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--by-day", action="store_true", help="Merge numeric video IDs as MM-Lifelong days.")
    args = parser.parse_args()
    if args.kind == "audio" and (args.provider != "qwen" or not args.model):
        parser.error("Speech transcription requires --provider qwen and an explicit ASR --model.")
    if args.kind == "ocr" and args.provider != "gemini":
        parser.error("OCR generation uses --provider gemini.")
    if args.detailed and (args.provider != "qwen" or args.kind != "captions"):
        parser.error("--detailed applies to Qwen captions.")
    if args.provider == "gemini":
        if args.base_url:
            parser.error("--base-url applies to the Qwen server.")
        args.model = args.model or "gemini-3.1-pro-preview"
    else:
        from Qwen_evaluation.client import DEFAULT_MODEL
        args.model = args.model or DEFAULT_MODEL
    jobs = prepare_cache(args)
    if args.provider == "gemini" and any(not retry_storage(dst.exists)() for _, dst in jobs):
        require_api_key("GEMINI_API_KEY")

    def process(job):
        return generate_one(*job, args)

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        succeeded = sum(pool.map(process, jobs))
    if succeeded != len(jobs):
        raise SystemExit(f"{len(jobs) - succeeded} incomplete clips. Repeat this command to resume.")
    count = markdown(args.cache_dir, args.output_dir, args.kind, by_day=args.by_day)
    print(f"Prepared {len(jobs)} clips across {count} video or day IDs.")


if __name__ == "__main__":
    main()

