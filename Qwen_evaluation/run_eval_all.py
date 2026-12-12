"""Run VideoLedger against a multimodal Qwen Chat Completions endpoint."""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "Qwen_evaluation"

from videoledger.memory import BASH_MEMORY_FILENAMES, build_memory_shell
from videoledger.runner import run_evaluation, EGO_BENCHMARKS
from videoledger.transcripts import write_chat_transcript
from .benchmarks import load_benchmark
from .client import call_qwen_chat
from .compaction import compact_messages_if_needed
from .tools import (
    MAX_CLIPS_PER_CALL, MAX_TOTAL_VIDEOS, build_tools_bash_multimem_openai,
    build_video_user_message, execute_tool_call_bash_multimem, has_tool_calls,
    openai_tool_calls_to_local, parse_qwen_tool_calls,
)
from .utils import (extract_final_letter, format_letter_list, keep_only_tool_call_blocks,
                    strip_tool_call_blocks, valid_letters_from_options)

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
    valid_letters: str,
    is_open_ended: bool = False,
    cutoff_label: str = "",
    audio_has_speakers: bool = False,
    tool_mode: str = "native",
) -> str:
    """One system prompt for every benchmark (bash-multi-memory mode).

    Text tools see the current question’s memories under stable virtual names.
    """
    is_ego = benchmark in EGO_BENCHMARKS
    is_mmlifelong = (benchmark == "mmlifelong")
    is_robot = (benchmark == "m3benchrobot")
    letter_list = format_letter_list(valid_letters) if valid_letters else ""

    # Per-benchmark timestamp-format example for the memory sections.
    if not is_ego or is_robot:
        fmt = "`HH:MM:SS-HH:MM:SS`"
        day_hint = ""
        vm_example_lines = [
            "<tool_call>",
            "<function=visual_memory>",
            "<parameter=timestamps>00:01:30, 00:05:00</parameter>",
            "</function>",
            "</tool_call>",
        ]
    elif is_mmlifelong:
        fmt = "Day 11 `00:02:30-00:03:00`"
        day_hint = "Day N"
        vm_example_lines = [
            "<tool_call>",
            "<function=visual_memory>",
            "<parameter=day>Day 4</parameter>",
            "<parameter=timestamps>00:02:30, 00:03:00</parameter>",
            "</function>",
            "</tool_call>",
        ]
    else:
        fmt = "DAY1 11:09:43-11:09:58"
        day_hint = "DAYn"
        vm_example_lines = [
            "<tool_call>",
            "<function=visual_memory>",
            "<parameter=day>DAY1</parameter>",
            "<parameter=timestamps>11:09:43, 11:10:13</parameter>",
            "</function>",
            "</tool_call>",
        ]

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
            parts.append(
                f"### {n}. Visual Memory (video clips)\n"
                "Use `visual_memory` to watch actual 30s video clips.\n"
                f"Provide the day ({day_hint}) and start timestamps found in "
                "the text memories.\n"
                f"Max {MAX_CLIPS_PER_CALL} clips per call, "
                f"{MAX_TOTAL_VIDEOS} clips total per question.\n\n"
            )
        else:
            parts.append(
                f"### {n}. Visual Memory (video clips)\n"
                "Use `visual_memory` to watch actual 30s video clips of THIS video.\n"
                "Provide start timestamps found in the text memories.\n"
                f"Max {MAX_CLIPS_PER_CALL} clips per call, "
                f"{MAX_TOTAL_VIDEOS} clips total per question.\n\n"
            )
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
        "its line number so you can follow up with a windowed `read`.\n\n"
    )

    if cutoff_label:
        parts.append(
            f"QUERY-TIME CUTOFF: **{cutoff_label}**\n"
            "The memories only contain clips ending at or before this time. "
            "Answer based ONLY on what happened up to this moment.\n"
            "Visual requests for clips past the cutoff will be refused.\n"
            "TEMPORAL SEMANTICS: the question is asked AT the cutoff moment, "
            "so 'now / just now' means the minutes right before the cutoff. "
            "For 'last time / previous ...' questions, the event happening AT "
            "the query time does NOT count — find the most recent occurrence "
            "BEFORE the ongoing one (there is usually a gap in time between "
            "them). Prefer evidence closest to (but before) the cutoff over "
            "matches from earlier days.\n\n"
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
            "  - caption: fast first probe for events, actions, objects — "
            "but skip it if the question is clearly about dialogue / "
            "on-screen text / fine visual detail.\n"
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
    parts.append(
        "You can mix and match — e.g. grep captions first to find candidate "
        "timestamps and then audio/visual to confirm, OR grep audio first "
        "and then captions to widen context. If a grep returns no matches, "
        "retry with synonyms / paraphrases or a different memory before "
        "falling back to a best guess.\n\n"
    )

    # -- Strategy (bring back the v2-era shell tactics) --
    example_fname = BASH_MEMORY_FILENAMES.get(memories[0], "caption_memory.md")
    parts.append(
        "Grep tactics — combine freely with shell pipes:\n"
        "  * `grep -niE 'kw1|kw2|kw3' <file>` — case-insensitive alternation "
        "for several keywords at once.\n"
        "  * `grep -niE 'kw' <file> -B 1 -A 1` — show one line of context on "
        "either side of each match.\n"
        "  * `... | head -n 20` — first N matches (earliest occurrences).\n"
        "  * `... | tail -n 20` — last N matches (most recent — use this for "
        "'last time / final / end of the video' questions).\n"
        "  * `grep -ciE 'kw' <file>` or `grep -niE 'kw' <file> | wc -l` — "
        "count how many times something occurs.\n"
        f"  * You can chain: `grep -niE 'kw' {example_fname} | tail -n 5`.\n\n"
    )

    if tool_mode == "openai":
        parts.append("Call the available functions using the structured tool interface.\n\n")
    else:
        tool_rule = ("Use a structured function call or the native XML form below."
                     if tool_mode == "hybrid" else "Output only the native XML tool call below.")
        parts.append(
            "CRITICAL TOOL-CALL RULES:\n"
            f"* If you need a tool: {tool_rule}\n"
            "* Do NOT put tool calls in hidden reasoning or thinking text.\n"
            "* Do NOT include prose in the same message as a tool call.\n"
            "* Do NOT use `find`, `locate`, `python`, `curl`, `ffmpeg` — all files are in "
            "the working directory.\n\n"
            "Tool-call format examples:\n"
            "<tool_call>\n"
            "<function=bash>\n"
            f"<parameter=command>grep -niE 'keyword|synonym' {example_fname}</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
            "<tool_call>\n"
            "<function=bash>\n"
            f"<parameter=command>grep -niE 'keyword' {example_fname} | tail -n 20</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
            "<tool_call>\n"
            "<function=read>\n"
            f"<parameter=path>{example_fname}</parameter>\n"
            "<parameter=offset>120</parameter>\n"
            "<parameter=limit>40</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
        )
        if has_visual:
            parts.append("\n".join(vm_example_lines) + "\n\n")

    # -- Answer format --
    if is_open_ended:
        parts.append(
            "ANSWER FORMAT:\n"
            "When ready, output a brief reasoning line followed by your final "
            "answer. Be concise and direct. Do NOT wrap the final answer in "
            "<tool_call> tags."
        )
    else:
        parts.append(
            "ANSWER FORMAT:\n"
            f"When ready, output brief reasoning followed by a single final "
            f"line containing ONLY one letter ({letter_list}). Do NOT wrap "
            "the final answer in <tool_call> tags."
        )
    return "".join(parts)


def build_user_message(
    question: str,
    choices: Any,
    memories: List[str],
    has_visual: bool,
    is_open_ended: bool,
    valid_letters: str,
) -> str:
    """User-side question + choices formatter."""
    mem_fnames = "/".join(
        BASH_MEMORY_FILENAMES.get(m, f"{m}_memory.md") for m in memories
    )
    if is_open_ended:
        parts = [f"Question: {question}", ""]
        hint = f"Use bash/read to grep the memory files ({mem_fnames})."
        if has_visual:
            hint += " Use visual_memory if needed."
        hint += " Then provide your answer concisely on the final line."
        parts.append(hint)
        return "\n".join(parts)

    parts = [f"Question: {question}", "", "Choices:"]
    if isinstance(choices, dict):
        for k in sorted(choices.keys()):
            parts.append(f"{k}. {choices[k]}")
    else:
        for i, c in enumerate(choices):
            parts.append(f"{chr(ord('A') + i)}. {c}")
    parts.append("")
    hint = f"Use bash/read to grep the memory files ({mem_fnames}) as needed."
    if has_visual:
        hint += " Use visual_memory for richer visual detail."
    hint += f" Answer with ONE letter ({valid_letters}) on the final line."
    parts.append(hint)
    return "\n".join(parts)


# ============================================================
# QA loop
# ============================================================

def _assistant_text_for_native(resp: Dict[str, Any]) -> str:
    """Pick the slot that contains the assistant text (content vs reasoning)."""
    content = resp.get("content") or ""
    reasoning = resp.get("reasoning_content") or ""
    if content:
        return content
    if has_tool_calls(reasoning):
        return reasoning
    return reasoning


def run_qa_for_row(
    *,
    qid: str,
    question: str,
    choices: Any,
    memory_files: Dict[str, Path],
    identity: str,
    benchmark: str,
    model: str,
    max_iters: int,
    max_tokens: int,
    temperature: float,
    enable_thinking: Optional[bool],
    visual_fps: Optional[float],
    visual_max_pixels: Optional[int],
    tool_mode: str,
    enable_compaction: bool,
    compact_threshold_tokens: int,
    compact_keep_tokens: int,
    compact_summary_tokens: int,
    transcripts_path: Optional[Path],
    gold_letter: str,
    visual: Optional[Tuple[str, Any]] = None,
    is_open_ended: bool = False,
    cutoff_label: str = "",
    cutoff_int: Optional[int] = None,
    audio_has_speakers: bool = False,
    base_url: Optional[str] = None,
) -> Tuple[Optional[str], int, Dict[str, int], int]:
    """Run one QA tool-calling episode (bash-multi-memory mode).

    `memory_files` maps memory name ('caption'/'audio'/'ocr') to the resolved
    markdown path for THIS question (ego benchmarks pass cutoff views).
    `visual` is None or (style, source):
        ("clips", video_dir) — non-ego: clips under <dir>/<uid>/
        ("ego", ClipIndex-like) — ego / mmlifelong: day+timestamp index

    Returns (final_text, n_iters, call_counts, compaction_count).
    """
    has_visual = visual is not None
    valid_letters = valid_letters_from_options(choices) if not is_open_ended else ""
    shell = build_memory_shell(memory_files)
    visual_style = "clips" if (has_visual and visual[0] == "clips") else "day_timestamps"
    memories = list(memory_files.keys())

    sys_prompt = build_system_instruction(
        benchmark, identity, memories, has_visual, valid_letters,
        is_open_ended=is_open_ended, cutoff_label=cutoff_label,
        audio_has_speakers=audio_has_speakers, tool_mode=tool_mode,
    )
    user_text = build_user_message(
        question, choices, memories, has_visual, is_open_ended, valid_letters,
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]

    send_openai_tools = tool_mode in {"openai", "hybrid"}
    tools_to_send = (build_tools_bash_multimem_openai(
                        memories, has_visual=has_visual, visual_style=visual_style)
                     if send_openai_tools else None)

    # Build extra_body with optional thinking + per-clip frame sampling.
    extra_body: Dict[str, Any] = {}
    if enable_thinking is not None:
        extra_body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    mm_kwargs: Dict[str, Any] = {}
    if visual_fps is not None:
        mm_kwargs["fps"] = float(visual_fps)
        mm_kwargs["do_sample_frames"] = True
    if visual_max_pixels is not None:
        mm_kwargs["max_pixels"] = int(visual_max_pixels)
    if mm_kwargs:
        extra_body["mm_processor_kwargs"] = mm_kwargs
    extra_body_arg: Optional[Dict[str, Any]] = extra_body if extra_body else None

    call_counts = {"caption": 0, "audio": 0, "ocr": 0, "visual": 0}
    total_videos_injected = 0
    compaction_count = 0
    final_text: Optional[str] = None
    last_iter = 0
    error_msg: Optional[str] = None

    def _bump_from_mem_hit(mem_hit: Optional[str]) -> None:
        if mem_hit and mem_hit in call_counts:
            call_counts[mem_hit] += 1

    try:
        for it in range(1, max_iters + 1):
            last_iter = it

            if enable_compaction:
                if compact_messages_if_needed(
                    messages=messages, model=model,
                    threshold_tokens=compact_threshold_tokens,
                    keep_tokens=compact_keep_tokens,
                    summary_max_tokens=compact_summary_tokens, base_url=base_url,
                ):
                    compaction_count += 1

            resp = call_qwen_chat(
                messages=messages, model_name=model, base_url=base_url,
                tools=tools_to_send,
                max_tokens=max_tokens, temperature=temperature,
                extra_body=extra_body_arg,
            )
            if resp is None:
                error_msg = "qwen call gave up after retries"
                break

            # Resample-on-empty: if the response has neither tool calls nor
            # final-answer content, retry up to MAX_EMPTY_RETRIES times so a
            # retry that produces tool calls (in `tool_calls` or as native XML
            # in reasoning_content) flows naturally into Path 1 / Path 2.
            max_empty_retries = 5
            empty_retries = 0
            while empty_retries < max_empty_retries:
                has_oai_tc = bool(resp.get("tool_calls"))
                native_text = _assistant_text_for_native(resp)
                has_native_tc = tool_mode != "openai" and has_tool_calls(native_text)
                has_content = bool((resp.get("content") or "").strip())
                if has_oai_tc or has_native_tc or has_content:
                    break
                empty_retries += 1
                logger.info(
                    f"{qid}: empty assistant response (no content, no tool calls); "
                    f"retry {empty_retries}/{max_empty_retries}"
                )
                resp_retry = call_qwen_chat(
                    messages=messages, model_name=model, base_url=base_url,
                    tools=tools_to_send,
                    max_tokens=max_tokens, temperature=temperature,
                    extra_body=extra_body_arg,
                )
                if resp_retry is None:
                    break
                resp = resp_retry

            openai_tool_calls = resp.get("tool_calls") or []
            content_for_native = _assistant_text_for_native(resp)

            # Path 1: server returned OpenAI-standard tool_calls.
            if openai_tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": openai_tool_calls,
                })
                if resp.get("reasoning_content"):
                    messages[-1]["reasoning_content"] = resp["reasoning_content"]
                pending_videos = []
                for tc in openai_tool_calls_to_local(openai_tool_calls):
                    text_result, video_paths, _clip_meta, mem_hit = execute_tool_call_bash_multimem(
                        tc, shell=shell, memory_files=memory_files,
                        visual=visual, video_uid=identity,
                        total_videos_injected=total_videos_injected,
                        cutoff_int=cutoff_int,
                    )
                    _bump_from_mem_hit(mem_hit)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "name": tc.get("name"),
                        "content": text_result,
                    })
                    if video_paths:
                        pending_videos.extend(video_paths)
                        total_videos_injected += len(video_paths)
                if pending_videos:
                    messages.append(build_video_user_message(pending_videos))
                continue

            # Path 2: Qwen native XML in content / reasoning_content.
            if tool_mode != "openai" and has_tool_calls(content_for_native):
                # Strip pre-tool-call preamble that isn't wrapped in
                # <think>...</think>. If the extraction yields "" (unclosed /
                # malformed <tool_call>) fall back to the original so the
                # assistant turn isn't empty.
                tool_calls_only = keep_only_tool_call_blocks(content_for_native)
                if not tool_calls_only:
                    tool_calls_only = content_for_native
                messages.append({"role": "assistant", "content": tool_calls_only})
                tool_calls = parse_qwen_tool_calls(content_for_native)
                if not tool_calls:
                    final_text = strip_tool_call_blocks(content_for_native)
                    break

                results_parts: List[str] = []
                paths_to_inject: List[Path] = []
                for tc in tool_calls:
                    text_result, video_paths, _clip_meta, mem_hit = execute_tool_call_bash_multimem(
                        tc, shell=shell, memory_files=memory_files,
                        visual=visual, video_uid=identity,
                        total_videos_injected=total_videos_injected,
                        cutoff_int=cutoff_int,
                    )
                    _bump_from_mem_hit(mem_hit)
                    results_parts.append(f"[Tool: {tc.get('name')}]\n{text_result}")
                    if video_paths:
                        paths_to_inject.extend(video_paths)
                        total_videos_injected += len(video_paths)

                messages.append({
                    "role": "user",
                    "content": ("<tool_response>\n"
                                + "\n\n".join(results_parts)
                                + "\n</tool_response>"),
                })
                if paths_to_inject:
                    messages.append(build_video_user_message(paths_to_inject))
                continue

            # Path 3: no tool call — final answer.
            # Only `content` counts as final; reasoning_content is NOT scored
            # (thinking-mode often burns max_tokens without emitting the final
            # letter, leaving content empty). Empty-content retries are
            # handled by the resample loop above.
            content_only = (resp.get("content") or "").strip()
            if content_only:
                final_text = content_only
                messages.append({"role": "assistant", "content": final_text})
            else:
                final_text = None
                error_msg = "empty assistant content (no final answer)"
            break
        else:
            # Max iters — force a final answer
            if is_open_ended:
                force_msg = (
                    "You have used all available tool calls. Stop calling tools "
                    "and give your final answer now, concisely."
                )
            else:
                force_msg = (
                    "You have used all available tool calls. Stop calling tools "
                    f"and produce your final answer now. The final line must be "
                    f"exactly one letter from {{{valid_letters}}}."
                )
            messages.append({"role": "user", "content": force_msg})
            resp = call_qwen_chat(
                messages=messages, model_name=model, base_url=base_url,
                tools=None, max_tokens=max_tokens, temperature=temperature,
                extra_body=extra_body_arg,
            )
            if resp is not None:
                forced_content = (resp.get("content") or "").strip()
                max_empty_retries = 5
                empty_retries = 0
                while not forced_content and empty_retries < max_empty_retries:
                    empty_retries += 1
                    logger.info(
                        f"{qid}: empty forced-final content; "
                        f"retry {empty_retries}/{max_empty_retries}"
                    )
                    forced_retry = call_qwen_chat(
                        messages=messages, model_name=model, base_url=base_url,
                        tools=None, max_tokens=max_tokens,
                        temperature=temperature,
                        extra_body=extra_body_arg,
                    )
                    if forced_retry is None:
                        break
                    forced_content = (forced_retry.get("content") or "").strip()
                if forced_content:
                    final_text = forced_content
                    messages.append({"role": "assistant", "content": final_text})
                else:
                    final_text = None
                    error_msg = error_msg or "empty assistant content (forced final)"
    except Exception as e:
        error_msg = error_msg or type(e).__name__
        raise
    finally:
        if transcripts_path is not None:
            write_chat_transcript(
                transcripts_path, qid, identity, question, choices, gold_letter,
                is_open_ended, cutoff_label, sys_prompt, messages, model,
                final_text, last_iter, call_counts, compaction_count=compaction_count,
                error=error_msg,
            )

    return final_text, last_iter, call_counts, compaction_count



def main():
    run_evaluation("Qwen", run_qa_for_row, load_rows=load_benchmark, extract_letter=extract_final_letter)


if __name__ == "__main__":
    main()
