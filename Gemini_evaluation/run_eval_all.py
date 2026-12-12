#!/usr/bin/env python3
"""Evaluate video QA using Gemini and per-question text and visual memories."""

import os
import sys
import time
import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google.genai import types

# Support both the package entry point and direct invocation of this script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "Gemini_evaluation"

from videoledger.storage import append_jsonl, retry_storage
from .utils import get_client
from videoledger.utils import index_to_letter, choices_letter_map
from videoledger.runner import run_evaluation, compute_summary, VIDEO_BENCHMARKS, EGO_BENCHMARKS
from .memories import (
    MAX_TOTAL_VIDEOS, exec_bash, exec_read, build_tools_bash_multimem,
    build_memory_shell, infer_memory_from_bash_command, BASH_MEMORY_FILENAMES,
    exec_visual_memory, exec_visual_localize_memory, exec_visual_memory_egolife,
    exec_visual_localize_memory_egolife, exec_visual_memory_mmlifelong,
)

__all__ = [
    "EGO_BENCHMARKS", "VIDEO_BENCHMARKS", "build_system_instruction", "compute_summary",
    "main", "run_qa_for_row",
]

logger = logging.getLogger(__name__)
# ============================================================
# Transcript serialization
# ============================================================

def _serialize_part(p: Any) -> Dict[str, Any]:
    """Convert a types.Part to a JSON-serializable dict."""
    out: Dict[str, Any] = {}
    text = getattr(p, "text", None)
    if text:
        out["text"] = text

    fc = getattr(p, "function_call", None)
    if fc:
        try:
            args = dict(fc.args) if fc.args else {}
        except Exception:
            args = {"_repr": str(fc.args)}
        out["function_call"] = {"name": getattr(fc, "name", ""), "args": args}

    fr = getattr(p, "function_response", None)
    if fr:
        try:
            resp = dict(fr.response) if fr.response else {}
        except Exception:
            resp = {"_repr": str(fr.response)}
        out["function_response"] = {"name": getattr(fr, "name", ""), "response": resp}

    inl = getattr(p, "inline_data", None)
    if inl:
        data_bytes = getattr(inl, "data", None)
        out["inline_data"] = {
            "mime_type": getattr(inl, "mime_type", ""),
            "size_bytes": len(data_bytes) if data_bytes else 0,
        }
    return out


def _serialize_contents(contents: List[Any]) -> List[Dict[str, Any]]:
    serialized: List[Dict[str, Any]] = []
    for c in contents:
        parts = getattr(c, "parts", None) or []
        serialized.append({
            "role": getattr(c, "role", ""),
            "parts": [_serialize_part(p) for p in parts],
        })
    return serialized


def _write_transcript(
    transcripts_path: Path,
    qid: str,
    identity: str,
    question: str,
    choices: List[str],
    gold_letter: str,
    is_open_ended: bool,
    cutoff_label: str,
    system_instruction: str,
    contents: List[Any],
    model: str,
    final_text: Optional[str],
    n_iters: int,
    call_counts: Dict[str, int],
    error: Optional[str] = None,
) -> None:
    """Append the transcript with media sizes in place of clip bytes."""
    try:
        retry_storage(transcripts_path.parent.mkdir)(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "qid": qid,
            "video_uid": identity,
            "question": question,
            "choices": choices,
            "gold_letter": gold_letter,
            "is_open_ended": is_open_ended,
            "cutoff_label": cutoff_label,
            "model": model,
            "system_instruction": system_instruction,
            "contents": _serialize_contents(contents),
            "final_text": final_text,
            "n_iters": n_iters,
            **{f"n_{k}_calls": v for k, v in call_counts.items()},
        }
        if error:
            payload["error"] = error
        append_jsonl(transcripts_path, payload)
    except Exception as e:
        logger.warning(f"{qid}: failed to save transcript: {e}")


# ============================================================
# System prompt builder (all benchmarks)
# ============================================================

# Per-memory system-prompt sections. `{fmt}` is the per-benchmark line-format
# example filled in by build_system_instruction.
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


def build_system_instruction(
    benchmark: str,
    identity: str,
    memories: List[str],
    has_visual: bool,
    has_localize: bool,
    n_choices: int,
    is_open_ended: bool = False,
    cutoff_label: str = "",
    audio_has_speakers: bool = False,
) -> str:
    """One system prompt for every benchmark (bash-multi-memory mode).

    Each question exposes only its available text memories at stable virtual filenames.
    """
    is_ego = benchmark in EGO_BENCHMARKS
    is_mmlifelong = (benchmark == "mmlifelong")
    is_robot = (benchmark == "m3benchrobot")

    # Per-benchmark timestamp-format example for the memory sections.
    if not is_ego or is_robot:
        fmt = "`HH:MM:SS-HH:MM:SS`"
        day_hint = ""
    elif is_mmlifelong:
        fmt = "Day 11 `00:02:30-00:03:00`"
        day_hint = "Day N"
    else:
        fmt = "DAY1 11:09:43-11:09:58"
        day_hint = "DAYn"

    parts: List[str] = []
    if is_robot:
        parts.append(
            "You are an expert long-video question-answering assistant for "
            "first-person footage recorded by a home service robot.\n"
            f"You are answering questions about the video **{identity}**.\n"
        )
    elif is_ego:
        parts.append(
            "You are an expert long-video question-answering assistant for "
            "first-person (egocentric) life-logging footage.\n"
        )
        if identity and not is_mmlifelong:
            parts.append(f"You are answering questions about the wearer **{identity}**.\n")
    else:
        parts.append(
            "You are an expert long-video question-answering assistant.\n"
            f"You are answering questions about the video **{identity}**.\n"
        )
    parts.append("\n## Memory Systems Available\n\n")

    n = 1
    for mem in memories:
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
        n += 1

    if has_visual:
        if is_ego and not is_robot:
            visual_block = (
                f"### {n}. Visual Memory (video clips)\n"
                "Use `visual_memory` to watch actual 30s video clips.\n"
                f"Provide the day ({day_hint}) and start timestamps found in "
                "the text memories.\n"
            )
        else:
            visual_block = (
                f"### {n}. Visual Memory (video clips)\n"
                "Use `visual_memory` to watch actual 30s video clips.\n"
                "Provide start timestamps found in the text memories.\n"
            )
        if has_localize:
            visual_block += (
                "If a 30s clip is too coarse for the question (e.g. you need "
                "to see the exact moment something happens), follow up with "
                "`visual_localize_memory`: it cuts a SHORT sub-segment "
                "(seconds-level window) from inside one 30s clip. Both tools "
                "share the same per-question video budget — use sub-clips "
                "judiciously.\n"
            )
        parts.append(visual_block + "\n")
        n += 1

    # -- How to access text memories --
    mem_fname_list = ", ".join(
        f"`{BASH_MEMORY_FILENAMES.get(m, m + '_memory.md')}`" for m in memories
    )
    parts.append(
        "## Accessing Text Memories\n"
        f"All text memories ({mem_fname_list}) live in a per-question "
        "working directory. Use these two tools to search them:\n"
        "  - `bash(command)` — run a shell command in the working directory. "
        "Prefer grep / awk / sed / head / tail / wc / sort / uniq and shell "
        "pipes (`|`). Do NOT use `find`, `locate`, `python`, `curl`, "
        "`ffmpeg`. The "
        "directory is READ-ONLY — do not write files. Never call bash just "
        "to `echo` a note (e.g. `echo Done`) — reason silently instead; "
        "every call costs a full turn.\n"
        "  - `read(path, offset?, limit?)` — read a file with pagination. "
        "This is a dedicated TOOL, not a shell command — never type "
        "`read ...` inside a bash command.\n"
        "Lines are sorted chronologically. Grep prefixes each match with "
        "its line number (`grep -n`) so you can follow up with a windowed "
        "`read`.\n\n"
    )

    if cutoff_label:
        parts.append(
            f"QUERY-TIME CUTOFF: **{cutoff_label}**\n"
            "The memories only contain clips ending at or before this time. "
            "Answer based ONLY on what happened up to this moment. "
            "Visual requests for clips past the cutoff will be refused.\n\n"
        )

    # -- Workflow --
    parts.append(
        "## Workflow\n"
        "There is NO required starting tool. Pick whichever memory is most "
        "relevant to the question, and chain them in any order. Common "
        "strengths:\n"
    )
    if "caption" in memories:
        parts.append(
            "  - caption: fast probe for events, actions, objects.\n"
        )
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
    if has_visual:
        parts.append(
            "  - visual_memory (30s clips): best for visual details (colors, "
            "objects, spatial relationships, actions) that text memories "
            "don't capture.\n"
        )
        if has_localize:
            parts.append(
                "  - visual_localize_memory: after a 30s clip, zoom into a "
                "few-second window when fine-grained timing matters.\n"
            )
    parts.append(
        "You can mix and match — e.g. grep captions first to find candidate "
        "timestamps and then audio/visual to confirm, OR grep audio first "
        "and then captions to widen context. If a grep returns no matches, "
        "retry with synonyms / paraphrases or a different memory before "
        "falling back to a best guess.\n"
    )

    # -- Grep tactics (shell ergonomics) --
    example_fname = BASH_MEMORY_FILENAMES.get(memories[0], "caption_memory.md")
    parts.append(
        "\nGrep tactics — combine freely with shell pipes:\n"
        "  * `grep -niE 'kw1|kw2|kw3' <file>` — case-insensitive alternation "
        "for several keywords at once.\n"
        "  * `grep -niE 'kw' <file> -B 1 -A 1` — show one line of context on "
        "either side of each match.\n"
        "  * `... | head -n 20` — first N matches (earliest occurrences).\n"
        "  * `... | tail -n 20` — last N matches (most recent — use this for "
        "'last time / final / end of the video' questions).\n"
        "  * `grep -ciE 'kw' <file>` or `grep -niE 'kw' <file> | wc -l` — "
        "count how many times something occurs.\n"
        f"  * You can chain: `grep -niE 'kw' {example_fname} | tail -n 5`.\n"
    )

    # -- Answer format --
    if is_open_ended:
        parts.append("\nANSWER FORMAT: Be concise and direct.")
    else:
        last_letter = index_to_letter(n_choices - 1)
        valid_str = "/".join([chr(ord("A") + i) for i in range(n_choices)])
        parts.append(
            f"\nIMPORTANT: This question has {n_choices} choices (A through {last_letter}).\n"
            f"ANSWER FORMAT: Final line must be ONLY one letter from {{{valid_str}}}."
        )
    return "".join(parts)


# ============================================================
# QA loop via genai SDK
# ============================================================

def run_qa_for_row(
    qid: str,
    question: str,
    choices: List[str],
    memory_files: Dict[str, Path],
    identity: str,
    benchmark: str,
    model: str,
    max_iters: int,
    max_tokens: int,
    temperature: float,
    visual: Optional[Tuple[str, Any]] = None,
    has_localize: bool = False,
    is_open_ended: bool = False,
    cutoff_label: str = "",
    cutoff_int: Optional[int] = None,
    gold_letter: str = "",
    transcripts_path: Optional[Path] = None,
    audio_has_speakers: bool = False,
    thinking_level: Optional[str] = None,
) -> Tuple[Optional[str], int, Dict[str, int]]:
    """Run one QA tool-calling episode (bash-multi-memory mode).

    `memory_files` maps memory name ('caption'/'audio'/'ocr') to the resolved
    markdown path for THIS question (ego benchmarks pass cutoff views).
    `visual` is None or (style, source):
        ("clips",      video_dir)             — standard: clips under <dir>/<uid>/
        ("egolife",    ClipIndex)             — ego: day+timestamp index
        ("mmlifelong", ClipIndexMMLifelong)   — mmlifelong: day+timestamp index

    Returns (answer_text, n_iters, call_counts) where call_counts has keys
    caption/audio/ocr/visual/localize.
    """
    has_visual = visual is not None
    visual_style = {"clips": "timestamps"}.get(visual[0], visual[0]) if has_visual else "timestamps"
    n_choices = len(choices)
    memories = list(memory_files.keys())

    system_instruction = build_system_instruction(
        benchmark, identity, memories, has_visual,
        has_localize=has_localize, n_choices=n_choices,
        is_open_ended=is_open_ended, cutoff_label=cutoff_label,
        audio_has_speakers=audio_has_speakers,
    )

    # User prompt
    mem_fnames = "/".join(
        BASH_MEMORY_FILENAMES.get(m, f"{m}_memory.md") for m in memories
    )
    if is_open_ended:
        user_text = (
            f"Question: {question}\n\n"
            f"Use bash/read to grep the memory files ({mem_fnames}) to find evidence. "
        )
        if has_visual:
            user_text += "Use visual_memory if needed. "
        user_text += "Then provide your answer concisely."
    else:
        valid_str = "/".join([chr(ord("A") + i) for i in range(n_choices)])
        user_parts = [f"Question: {question}", "", "Choices:"]
        for letter, text in choices_letter_map(choices).items():
            user_parts.append(f"{letter}. {text}")
        user_parts.append("")
        hint = f"Use bash/read to grep the memory files ({mem_fnames}) as needed."
        if has_visual:
            hint += " Use visual_memory for richer visual detail."
        if has_localize:
            hint += " Use visual_localize_memory to zoom into a few-second window."
        hint += f" Answer with ONE letter ({valid_str}) on the final line."
        user_parts.append(hint)
        user_text = "\n".join(user_parts)

    tools = build_tools_bash_multimem(
        memories, has_visual=has_visual,
        has_localize=has_localize, visual_style=visual_style,
    )
    contents: List[types.Content] = [
        types.Content(role="user", parts=[types.Part(text=user_text)])
    ]

    client = get_client()
    memory_shell = None
    thinking_config: Optional[types.ThinkingConfig] = None
    if thinking_level:
        thinking_config = types.ThinkingConfig(
            thinking_level=thinking_level.upper())
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_tokens,
        tools=tools,
        thinking_config=thinking_config,
    )

    call_counts = {"caption": 0, "audio": 0, "ocr": 0, "visual": 0, "localize": 0}
    # Seconds-based cutoff for the standard "clips" visual style
    # (m3benchrobot): cutoff_int uses the day-0 HHMMSScc integer scheme.
    clips_cutoff_sec: Optional[int] = None
    if (cutoff_int is not None and has_visual and visual[0] == "clips"):
        _hms = (cutoff_int % 10 ** 8) // 100
        clips_cutoff_sec = ((_hms // 10000) * 3600
                            + ((_hms // 100) % 100) * 60 + _hms % 100)
    total_videos_injected = 0
    # Count raw MP4 bytes before base64 encoding to decide when later
    # visual tool calls should use the FFmpeg downscale cache.
    #
    # Tunable via env: GEMINI_VIDEO_PAYLOAD_BUDGET_MB (default 50).
    # Independently of this cumulative budget, any SINGLE clip larger than
    # GEMINI_VIDEO_SINGLE_CLIP_MAX_MB (default 20) is downscaled at load time
    # regardless — see memories._load_clip_b64.
    _budget_mb = float(os.environ.get("GEMINI_VIDEO_PAYLOAD_BUDGET_MB", "50"))
    payload_budget_bytes = int(_budget_mb * 1024 * 1024)
    payload_bytes_used = 0
    final_text: Optional[str] = None
    last_iter = 0

    def _save_transcript(error: Optional[str] = None) -> None:
        if transcripts_path is not None:
            _write_transcript(
                transcripts_path, qid, identity, question, choices, gold_letter,
                is_open_ended, cutoff_label, system_instruction, contents, model,
                final_text, last_iter, call_counts, error=error,
            )

    for it in range(1, max_iters + 1):
        last_iter = it

        # API call with retries
        try:
            last_api_err = None
            for _retry in range(5):
                try:
                    response = client.models.generate_content(
                        model=model, contents=contents, config=config,
                    )
                    assert response.candidates[0].content.parts is not None
                    last_api_err = None
                    break
                except Exception as e:
                    last_api_err = e
                    if _retry < 4:
                        time.sleep(2.0 * (2 ** _retry))
            if last_api_err is not None:
                raise last_api_err
        except Exception as e:
            logger.warning(f"{qid} iter {it}: API error after 5 retries: {type(e).__name__}")
            _save_transcript(error=f"API error after 5 retries: {type(e).__name__}")
            return None, last_iter, call_counts

        candidate = response.candidates[0]
        response_content = candidate.content
        contents.append(response_content)

        function_calls = [p for p in response_content.parts if p.function_call]

        if not function_calls:
            text_parts = [p.text for p in response_content.parts if p.text]
            candidate_text = "\n".join(text_parts) if text_parts else ""

            # Gemini can return a candidate whose parts array is present but
            # empty (typically finish_reason ∈ {MAX_TOKENS, SAFETY, RECITATION},
            # or a spurious empty turn). The retry loop above wraps API-side
            # exceptions only; an empty-but-successful response would slip
            # through and the question would get predicted_letter=None with no
            # diagnostic. Retry up to 5 times on empty text, capturing
            # finish_reason so nulls are traceable in the log.
            if not candidate_text.strip():
                # Roll back the empty turn we already appended so we don't
                # leave an empty model turn stranded in `contents`.
                contents.pop()
                _empty_reason = getattr(candidate, "finish_reason", None)
                recovered = False
                empty_retries = 0
                while empty_retries < 5:
                    empty_retries += 1
                    try:
                        response = client.models.generate_content(
                            model=model, contents=contents, config=config,
                        )
                        assert response.candidates[0].content.parts is not None
                    except Exception as e:
                        logger.warning(
                            f"{qid} iter {it}: empty-response retry "
                            f"{empty_retries}/5 raised: {type(e).__name__}"
                        )
                        if empty_retries < 5:
                            time.sleep(2.0 * (2 ** (empty_retries - 1)))
                        continue

                    candidate = response.candidates[0]
                    response_content = candidate.content
                    contents.append(response_content)
                    function_calls = [p for p in response_content.parts
                                      if p.function_call]
                    if function_calls:
                        # Retry produced a tool call — fall through to the
                        # tool-executing section below.
                        recovered = True
                        break
                    text_parts = [p.text for p in response_content.parts
                                  if p.text]
                    candidate_text = "\n".join(text_parts) if text_parts else ""
                    if candidate_text.strip():
                        final_text = candidate_text
                        recovered = True
                        break
                    # Still empty — roll it back and try again.
                    contents.pop()
                    _empty_reason = getattr(candidate, "finish_reason",
                                            _empty_reason)
                    if empty_retries < 5:
                        time.sleep(2.0 * (2 ** (empty_retries - 1)))

                if not recovered:
                    logger.warning(
                        f"{qid} iter {it}: empty response after 5 retries "
                        f"(finish_reason={_empty_reason})"
                    )
                    final_text = ""
                    break

                if not function_calls:
                    # We recovered with a non-empty text answer.
                    break
                # else: fall through with a fresh function_calls list.
            else:
                final_text = candidate_text
                break

        # Execute function calls
        fn_response_parts: List[types.Part] = []
        # Accumulate inline video parts across ALL video-tool calls this turn
        # (Gemini can emit multiple in a single turn). Plain assignment would
        # silently drop all but the last call's clip bytes — the text
        # summaries would survive but the model would only see one video.
        video_inject: List[types.Part] = []

        def _respond(name: str, fc_id: Any, result_text: str) -> None:
            fn_response_parts.append(types.Part(
                function_response=types.FunctionResponse(
                    name=name, id=fc_id, response={"result": result_text}
                )
            ))

        def _inject_videos(header: str, videos: List[Dict[str, Any]]) -> None:
            nonlocal total_videos_injected, payload_bytes_used
            vid_parts: List[types.Part] = [types.Part(text=header)]
            for vid_info in videos:
                video_bytes = base64.b64decode(vid_info["b64"])
                vid_parts.append(types.Part(
                    inline_data=types.Blob(mime_type="video/mp4", data=video_bytes)
                ))
                payload_bytes_used += vid_info.get("raw_bytes", len(video_bytes))
            video_inject.extend(vid_parts)
            total_videos_injected += len(videos)

        for part in function_calls:
            fc = part.function_call
            name = fc.name
            args = dict(fc.args) if fc.args else {}

            if name == "bash":
                cmd = str(args.get("command", ""))
                mem_hit = infer_memory_from_bash_command(cmd, memory_files)
                if mem_hit in call_counts:
                    call_counts[mem_hit] += 1
                if memory_shell is None:
                    memory_shell = build_memory_shell(memory_files)
                _respond(name, fc.id, exec_bash(
                    args, memory_shell,
                    has_audio=("audio" in memory_files),
                    has_ocr=("ocr" in memory_files),
                    has_visual=has_visual))

            elif name == "read":
                raw_path = str(args.get("path", ""))
                mem_hit = infer_memory_from_bash_command(raw_path, memory_files)
                if mem_hit in call_counts:
                    call_counts[mem_hit] += 1
                _respond(name, fc.id, exec_read(args, memory_files))

            elif name in ("visual_memory", "visual_localize_memory") and has_visual:
                is_localize = (name == "visual_localize_memory")
                if is_localize and not has_localize:
                    _respond(name, fc.id, f"Error: unknown tool '{name}'")
                    continue
                call_counts["localize" if is_localize else "visual"] += 1

                remaining_budget = MAX_TOTAL_VIDEOS - total_videos_injected
                if remaining_budget <= 0:
                    _respond(name, fc.id, (
                        f"Error: Video budget exhausted "
                        f"({total_videos_injected}/{MAX_TOTAL_VIDEOS} videos used). "
                        "Answer based on information you already have."
                    ))
                    continue

                force_ds = payload_bytes_used >= payload_budget_bytes
                # Account for clips returned together in the current turn.
                payload_remaining = max(0, payload_budget_bytes - payload_bytes_used)
                style, source = visual
                if is_localize and style == "egolife":
                    result = exec_visual_localize_memory_egolife(
                        args, source, force_downscale=force_ds,
                        payload_remaining=payload_remaining,
                        cutoff_int=cutoff_int)
                elif is_localize:
                    result = exec_visual_localize_memory(
                        args, source, identity, force_downscale=force_ds,
                        payload_remaining=payload_remaining,
                        cutoff_sec=clips_cutoff_sec)
                elif style == "clips":
                    result = exec_visual_memory(
                        args, source, identity, force_downscale=force_ds,
                        payload_remaining=payload_remaining,
                        cutoff_sec=clips_cutoff_sec)
                elif style == "egolife":
                    result = exec_visual_memory_egolife(
                        args, source, force_downscale=force_ds,
                        payload_remaining=payload_remaining,
                        cutoff_int=cutoff_int)
                else:  # mmlifelong
                    result = exec_visual_memory_mmlifelong(
                        args, source, force_downscale=force_ds,
                        payload_remaining=payload_remaining,
                        cutoff_int=cutoff_int)

                text_summary = result["text"]
                videos = result.get("videos", [])
                if len(videos) > remaining_budget:
                    videos = videos[:remaining_budget]
                    text_summary += (
                        f"\n[WARNING: Only {remaining_budget} video(s) loaded "
                        f"due to {MAX_TOTAL_VIDEOS}-video limit.]"
                    )
                _respond(name, fc.id, text_summary)

                if videos:
                    kind = "sub-clip(s)" if is_localize else "clip(s)"
                    _inject_videos(
                        f"[Visual memory: {len(videos)} {kind} | "
                        f"Total used: {total_videos_injected + len(videos)}"
                        f"/{MAX_TOTAL_VIDEOS}]",
                        videos,
                    )

            else:
                _respond(name, fc.id, f"Error: unknown tool '{name}'")

        contents.append(types.Content(role="user", parts=fn_response_parts))
        if video_inject:
            contents.append(types.Content(role="user", parts=video_inject))

    else:
        # Max iters — force final answer. Retry up to 5 times on both raised
        # exceptions AND empty/whitespace-only responses, capturing
        # finish_reason so MAX_TOKENS-style truncation is visible in the log.
        if is_open_ended:
            force_msg = "Stop calling tools. Give your final answer concisely."
        else:
            valid_str = "/".join([chr(ord("A") + i) for i in range(n_choices)])
            force_msg = f"Stop calling tools. Final answer: one letter ({valid_str})."
        contents.append(types.Content(
            role="user", parts=[types.Part(text=force_msg)]
        ))
        last_forced_err: Optional[Exception] = None
        for _retry in range(5):
            try:
                forced = client.models.generate_content(
                    model=model, contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                        thinking_config=thinking_config,
                    ),
                )
                cand = forced.candidates[0]
                finish_reason = getattr(cand, "finish_reason", None)
                parts = cand.content.parts if cand.content else None
                text_parts = [p.text for p in (parts or []) if p.text]
                candidate_text = "\n".join(text_parts) if text_parts else ""
                if candidate_text.strip():
                    final_text = candidate_text
                    # Mirror the main loop's `contents.append(response_content)`
                    # so the saved transcript shows the model's final reply
                    # after the "Stop calling tools..." user turn.
                    if cand.content is not None:
                        contents.append(cand.content)
                    last_forced_err = None
                    break
                # Empty / whitespace-only output → treat as retriable.
                last_forced_err = RuntimeError(
                    f"empty forced-final response (finish_reason={finish_reason})"
                )
            except Exception as e:
                last_forced_err = e
            if _retry < 4:
                time.sleep(2.0 * (2 ** _retry))
        if last_forced_err is not None:
            logger.warning(
                f"{qid} forced-final failed after 5 retries: {type(last_forced_err).__name__}"
            )

    _save_transcript()
    return final_text, last_iter, call_counts


def main():
    run_evaluation("Gemini", run_qa_for_row)


if __name__ == "__main__":
    main()
