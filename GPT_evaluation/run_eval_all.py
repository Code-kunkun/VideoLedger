"""Run VideoLedger with the OpenAI Chat Completions API."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "GPT_evaluation"

from videoledger.memory import BASH_MEMORY_FILENAMES, build_memory_shell, exec_bash, exec_read, infer_memory_from_bash_command
from videoledger.runner import EGO_BENCHMARKS, run_evaluation
from videoledger.transcripts import write_chat_transcript
from videoledger.utils import choices_letter_map, index_to_letter
from .client import call_gpt_chat, ContentPolicyError
from .memories import (
    MAX_IMAGES_PER_QUESTION, build_tools_bash_multimem,
    exec_visual_memory, exec_visual_localize_memory,
    exec_visual_memory_egolife, exec_visual_localize_memory_egolife,
    exec_visual_memory_mmlifelong,
)

logger = logging.getLogger(__name__)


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

    Text tools see the enabled memories under stable virtual filenames.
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
                "Use `visual_memory` to view FRAMES sampled from 30s video clips.\n"
                f"Provide the day ({day_hint}) and start timestamps found in "
                "the text memories.\n"
            )
        else:
            visual_block = (
                f"### {n}. Visual Memory (video clips)\n"
                "Use `visual_memory` to view FRAMES sampled from 30s video clips.\n"
                "Provide start timestamps found in the text memories.\n"
            )
        if has_localize:
            visual_block += (
                "If a 30s clip is too coarse for the question (e.g. you need "
                "to see the exact moment something happens), follow up with "
                "`visual_localize_memory`: it samples frames densely from a SHORT "
                "window (seconds-level) inside one 30s clip. Both tools share "
                "the same per-question image budget — use it judiciously.\n"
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
        "working directory. Search them with a real shell via two tools:\n"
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


def _strip_last_image_batch(messages: List[Dict[str, Any]]) -> int:
    """Replace image_url parts in the most recent user message with a text
    placeholder, keeping any accompanying text parts intact.

    Called when the API rejects the payload with a content_policy_violation
    — the offending batch is (almost certainly) the last batch of frames
    injected by visual_memory / visual_localize_memory. Returns the number
    of images stripped (0 if no image-bearing message was found).
    """
    for msg in reversed(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        img_parts = [p for p in content
                     if isinstance(p, dict) and p.get("type") == "image_url"]
        if not img_parts:
            continue
        kept = [p for p in content
                if not (isinstance(p, dict) and p.get("type") == "image_url")]
        kept.append({
            "type": "text",
            "text": (f"[{len(img_parts)} frame(s) omitted — the content "
                     "safety system rejected these images. Answer from the "
                     "text memories instead, or request different clips.]"),
        })
        msg["content"] = kept
        return len(img_parts)
    return 0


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
    temperature: Optional[float],
    visual: Optional[Tuple[str, Any]] = None,
    has_localize: bool = False,
    is_open_ended: bool = False,
    cutoff_label: str = "",
    cutoff_int: Optional[int] = None,
    gold_letter: str = "",
    transcripts_path: Optional[Path] = None,
    audio_has_speakers: bool = False,
    reasoning_effort: Optional[str] = None,
) -> Tuple[Optional[str], int, Dict[str, int]]:
    """Run one QA tool-calling episode (bash-multi-memory, GPT).

    `memory_files` maps memory name ('caption'/'audio'/'ocr') to the resolved
    markdown path for THIS question (ego benchmarks pass cutoff views).
    `visual` is None or (style, source):
        ("clips",      video_dir)             — standard: clips under <dir>/<uid>/
        ("egolife",    ClipIndex)             — ego: day+timestamp index
        ("mmlifelong", ClipIndexMMLifelong)   — mmlifelong: day+timestamp index

    Visual tools return FRAMES (base64 JPEGs) which are injected as
    image_url content parts, capped at MAX_IMAGES_PER_QUESTION per question.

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
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_text},
    ]

    call_counts = {"caption": 0, "audio": 0, "ocr": 0, "visual": 0, "localize": 0}
    # Seconds-based cutoff for the standard "clips" visual style
    # (m3benchrobot): cutoff_int uses the day-0 HHMMSScc integer scheme.
    clips_cutoff_sec: Optional[int] = None
    if (cutoff_int is not None and has_visual and visual[0] == "clips"):
        _hms = (cutoff_int % 10 ** 8) // 100
        clips_cutoff_sec = ((_hms // 10000) * 3600
                            + ((_hms // 100) % 100) * 60 + _hms % 100)
    total_images_used = 0
    final_text: Optional[str] = None
    last_iter = 0

    shell = build_memory_shell(memory_files)

    def _save_transcript(error: Optional[str] = None) -> None:
        if transcripts_path is not None:
            write_chat_transcript(
                transcripts_path, qid, identity, question, choices, gold_letter,
                is_open_ended, cutoff_label, system_instruction, messages, model,
                final_text, last_iter, call_counts, error=error,
            )

    for it in range(1, max_iters + 1):
        last_iter = it

        # call_gpt_chat retries transport errors internally; this outer
        # loop additionally retries empty responses (no tool_calls AND
        # whitespace-only content), which would otherwise end the episode
        # with predicted_letter=None and no diagnostic.
        msg: Optional[Dict[str, Any]] = None
        for empty_retry in range(5):
            try:
                msg = call_gpt_chat(
                    messages=messages, model_name=model,
                    tools=tools, tool_choice="auto",
                    max_tokens=max_tokens, temperature=temperature,
                    reasoning_effort=reasoning_effort,
                )
            except ContentPolicyError as e:
                # Deterministic rejection — retrying with the same images
                # will always fail. Strip the most recent image batch from
                # the conversation and let the model continue on text
                # evidence alone.
                n_dropped = _strip_last_image_batch(messages)
                logger.warning(
                    f"{qid} iter {it}: content policy violation; dropped "
                    f"{n_dropped} image(s) from the last visual_memory turn "
                    f"and retrying (attempt {empty_retry + 1}/5)."
                )
                if n_dropped == 0:
                    logger.error(
                        f"{qid} iter {it}: content policy violation with no "
                        f"images to drop — giving up: {e}"
                    )
                    _save_transcript(error=f"content policy violation: {e}")
                    return None, last_iter, call_counts
                continue
            if msg is None:
                break
            if msg.get("tool_calls") or (msg.get("content") or "").strip():
                break
            logger.warning(f"{qid} iter {it}: empty response "
                           f"(retry {empty_retry + 1}/5)")
            time.sleep(2.0 * (2 ** empty_retry))
        if msg is None:
            logger.warning(f"{qid} iter {it}: API error after retries")
            _save_transcript(error="API error after retries")
            return None, last_iter, call_counts

        assistant_entry: Dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content"),
        }
        if msg.get("tool_calls"):
            assistant_entry["tool_calls"] = msg["tool_calls"]
        messages.append(assistant_entry)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            final_text = msg.get("content") or ""
            break

        frame_parts = []
        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{qid}_{it}_{len(messages)}"
            fn = tc.get("function", {}) or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception as e:
                messages.append({
                    "role": "tool", "tool_call_id": tc_id, "name": name,
                    "content": f"Error parsing tool arguments JSON: {e}\nraw: {raw_args}",
                })
                continue
            if not isinstance(args, dict):
                args = {}

            if name == "bash":
                cmd = str(args.get("command", ""))
                mem_hit = infer_memory_from_bash_command(cmd, memory_files)
                if mem_hit in call_counts:
                    call_counts[mem_hit] += 1
                result_text = exec_bash(
                    args, shell,
                    has_audio=("audio" in memory_files),
                    has_ocr=("ocr" in memory_files),
                    has_visual=has_visual)
                messages.append({
                    "role": "tool", "tool_call_id": tc_id, "name": name,
                    "content": result_text,
                })

            elif name == "read":
                raw_path = str(args.get("path", ""))
                mem_hit = infer_memory_from_bash_command(raw_path, memory_files)
                if mem_hit in call_counts:
                    call_counts[mem_hit] += 1
                messages.append({
                    "role": "tool", "tool_call_id": tc_id, "name": name,
                    "content": exec_read(args, memory_files),
                })

            elif name in ("visual_memory", "visual_localize_memory") and has_visual:
                is_localize = (name == "visual_localize_memory")
                if is_localize and not has_localize:
                    messages.append({
                        "role": "tool", "tool_call_id": tc_id, "name": name,
                        "content": f"Error: unknown tool '{name}'",
                    })
                    continue
                call_counts["localize" if is_localize else "visual"] += 1

                remaining_budget = MAX_IMAGES_PER_QUESTION - total_images_used
                if remaining_budget <= 0:
                    messages.append({
                        "role": "tool", "tool_call_id": tc_id, "name": name,
                        "content": (
                            f"Error: Image budget exhausted "
                            f"({total_images_used}/{MAX_IMAGES_PER_QUESTION} images used). "
                            "Answer based on information you already have."
                        ),
                    })
                    continue

                style, source = visual
                if is_localize and style == "egolife":
                    result = exec_visual_localize_memory_egolife(
                        args, source, image_budget=remaining_budget,
                        cutoff_int=cutoff_int)
                elif is_localize:
                    result = exec_visual_localize_memory(
                        args, source, identity, image_budget=remaining_budget,
                        cutoff_sec=clips_cutoff_sec)
                elif style == "clips":
                    result = exec_visual_memory(
                        args, source, identity, image_budget=remaining_budget,
                        cutoff_sec=clips_cutoff_sec)
                elif style == "egolife":
                    result = exec_visual_memory_egolife(
                        args, source, image_budget=remaining_budget,
                        cutoff_int=cutoff_int)
                else:  # mmlifelong
                    result = exec_visual_memory_mmlifelong(
                        args, source, image_budget=remaining_budget,
                        cutoff_int=cutoff_int)

                text_summary = result.get("text", "")
                images = result.get("images") or []
                if len(images) > remaining_budget:
                    images = images[:remaining_budget]
                    text_summary += (
                        f"\n[WARNING: only {remaining_budget} frame(s) kept "
                        f"due to the {MAX_IMAGES_PER_QUESTION}-image limit.]"
                    )
                total_images_used += len(images)

                if images:
                    budget_info = (
                        f"\n[Frames: {len(images)} loaded | "
                        f"Total used: {total_images_used}/{MAX_IMAGES_PER_QUESTION} | "
                        f"Remaining: {MAX_IMAGES_PER_QUESTION - total_images_used}]"
                    )
                    messages.append({
                        "role": "tool", "tool_call_id": tc_id, "name": name,
                        "content": text_summary + budget_info +
                                   "\n[Frames attached in the next message.]",
                    })
                    content_parts: List[Dict[str, Any]] = [{
                        "type": "text",
                        "text": (f"[Visual memory: {len(images)} frame(s) | "
                                 f"Total used: {total_images_used}"
                                 f"/{MAX_IMAGES_PER_QUESTION}]"),
                    }]
                    for img_b64 in images:
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_b64}"
                            },
                        })
                    frame_parts.extend(content_parts)
                else:
                    messages.append({
                        "role": "tool", "tool_call_id": tc_id, "name": name,
                        "content": text_summary,
                    })

            else:
                known = ["bash", "read"]
                if has_visual:
                    known.append("visual_memory")
                    if has_localize:
                        known.append("visual_localize_memory")
                messages.append({
                    "role": "tool", "tool_call_id": tc_id, "name": name,
                    "content": f"Error: unknown tool {name!r}. "
                               f"Known: {', '.join(known)}",
                })

        # Chat Completions requires a tool reply for every call before the next user turn.
        if frame_parts:
            messages.append({"role": "user", "content": frame_parts})

    else:
        # Max iters — force final answer. Retry on both failed calls and
        # empty/whitespace-only responses.
        if is_open_ended:
            force_msg = "Stop calling tools. Give your final answer concisely."
        else:
            valid_str = "/".join([chr(ord("A") + i) for i in range(n_choices)])
            force_msg = f"Stop calling tools. Final answer: one letter ({valid_str})."
        messages.append({"role": "user", "content": force_msg})
        for _retry in range(5):
            try:
                forced = call_gpt_chat(
                    messages=messages, model_name=model,
                    tools=None, tool_choice=None,
                    max_tokens=max_tokens, temperature=temperature,
                    reasoning_effort=reasoning_effort,
                )
            except ContentPolicyError as e:
                n_dropped = _strip_last_image_batch(messages)
                logger.warning(
                    f"{qid} forced-final: content policy violation; dropped "
                    f"{n_dropped} image(s) and retrying."
                )
                if n_dropped == 0:
                    logger.error(
                        f"{qid} forced-final: content policy with no images "
                        f"to drop — giving up: {e}"
                    )
                    break
                continue
            if forced is not None:
                candidate_text = forced.get("content") or ""
                if candidate_text.strip():
                    final_text = candidate_text
                    messages.append({"role": "assistant", "content": final_text})
                    break
            if _retry < 4:
                time.sleep(2.0 * (2 ** _retry))
        if final_text is None:
            logger.warning(f"{qid} forced-final failed after 5 retries")

    _save_transcript()
    return final_text, last_iter, call_counts



def main():
    run_evaluation("GPT", run_qa_for_row)


if __name__ == "__main__":
    main()
