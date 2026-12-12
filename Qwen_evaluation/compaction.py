#!/usr/bin/env python3
"""
Per-question conversation compaction for Qwen tool-calling eval.

Why: Caption-grep evaluations regularly run 10+ tool rounds, with each `grep`
result yielding many KB of caption text. Without compaction, the message
history blows past the model's context. We summarize the older portion of
the conversation into a single "compaction summary" user message and keep
recent messages verbatim, preserving working-memory fidelity.

Text-only: video clips injected via visual_memory pass through untouched.
"""

import json
import logging
from typing import Any, Dict, List

from .client import call_qwen_chat
from .utils import strip_tool_call_blocks
from videoledger.transcripts import media_metadata

logger = logging.getLogger(__name__)


# ============================================================
# Constants
# ============================================================

COMPACTION_SUMMARY_PREFIX = "[Compaction summary for this question]"
DEFAULT_COMPACT_THRESHOLD_TOKENS = 28000
DEFAULT_COMPACT_KEEP_TOKENS = 12000
DEFAULT_COMPACT_SUMMARY_TOKENS = 2048


# ============================================================
# Token estimation (cheap chars/4 approximation)
# ============================================================

def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(media_metadata(content), ensure_ascii=False)
    except Exception:
        return str(content)


def _message_text_for_estimate(msg: Dict[str, Any]) -> str:
    parts = [str(msg.get("role", "")), _content_to_text(msg.get("content"))]
    if msg.get("tool_calls"):
        parts.append(json.dumps(msg.get("tool_calls"), ensure_ascii=False))
    if msg.get("name"):
        parts.append(str(msg.get("name")))
    return "\n".join(parts)


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    return max(1, sum(len(_message_text_for_estimate(m)) for m in messages) // 4)


# ============================================================
# Helpers
# ============================================================

def _is_compaction_summary(msg: Dict[str, Any]) -> bool:
    return (
        msg.get("role") == "user"
        and isinstance(msg.get("content"), str)
        and msg["content"].startswith(COMPACTION_SUMMARY_PREFIX)
    )


def _native_tool_response_message(msg: Dict[str, Any]) -> bool:
    return (msg.get("role") == "user"
            and _content_to_text(msg.get("content")).lstrip().startswith("<tool_response>"))


def _openai_tool_message(msg: Dict[str, Any]) -> bool:
    return msg.get("role") == "tool"


def _adjust_keep_start_for_tool_pairs(messages: List[Dict[str, Any]],
                                      history_start: int,
                                      keep_start: int) -> int:
    """Avoid retaining a tool result without the assistant tool call that caused it."""
    while history_start < keep_start < len(messages):
        msg = messages[keep_start]
        content = msg.get("content")
        is_media = isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "video_url" for part in content
        )
        if not (_openai_tool_message(msg) or _native_tool_response_message(msg) or is_media):
            break
        keep_start -= 1
    return keep_start


def _shorten_for_compaction(text: str, limit: int = 12000) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2:]
    return head + f"\n...[{len(text) - limit} characters omitted for compaction]...\n" + tail


def _serialize_message_for_compaction(msg: Dict[str, Any]) -> str:
    role = msg.get("role", "?")
    name = f" name={msg.get('name')}" if msg.get("name") else ""
    content = _shorten_for_compaction(_content_to_text(msg.get("content")))
    chunks = [f"[{role}{name}]\n{content}".rstrip()]
    if msg.get("tool_calls"):
        chunks.append(
            "[tool_calls]\n"
            + _shorten_for_compaction(json.dumps(msg["tool_calls"], ensure_ascii=False))
        )
    return "\n".join(chunks)


def _build_compaction_prompt(
    original_question: str,
    old_summary: str,
    segment: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    serialized = "\n\n---\n\n".join(_serialize_message_for_compaction(m) for m in segment)
    user_parts = [
        "Summarize the older part of a long-video QA tool-use conversation so "
        "the model can continue answering the same question.",
        "",
        "Preserve only operationally useful information:",
        "- the question and candidate choices being answered",
        "- search keywords and commands already tried",
        "- concrete evidence found in caption snippets, including DAY/time labels",
        "- failed searches or missing evidence",
        "- any tentative conclusion or remaining next steps",
        "",
        "Do not invent evidence. Keep the summary concise but specific.",
        "",
        "Original question and choices:",
        original_question,
    ]
    if old_summary:
        user_parts.extend(["", "Existing summary to update:", old_summary])
    user_parts.extend(["", "Older conversation segment to compress:", serialized])
    return [
        {
            "role": "system",
            "content": (
                "You compress long model/tool conversations into faithful working memory. "
                "Output plain text only; do not call tools."
            ),
        },
        {"role": "user", "content": "\n".join(user_parts)},
    ]


# ============================================================
# Compaction entry point
# ============================================================

def compact_messages_if_needed(
    messages: List[Dict[str, Any]],
    model: str,
    threshold_tokens: int = DEFAULT_COMPACT_THRESHOLD_TOKENS,
    keep_tokens: int = DEFAULT_COMPACT_KEEP_TOKENS,
    summary_max_tokens: int = DEFAULT_COMPACT_SUMMARY_TOKENS,
    base_url: str | None = None,
) -> bool:
    """If messages exceed `threshold_tokens`, summarize the older portion and
    rebuild with [system, summary, original_user, ...recent_window].

    Returns True if a compaction was performed.
    """
    if threshold_tokens <= 0 or len(messages) <= 3:
        return False
    total_tokens = estimate_messages_tokens(messages)
    if total_tokens <= threshold_tokens:
        return False

    summary_idx = 1 if len(messages) > 1 and _is_compaction_summary(messages[1]) else None
    original_user_idx = 2 if summary_idx is not None else 1
    history_start = original_user_idx + 1
    if len(messages) <= history_start + 1:
        return False

    recent_tokens = 0
    keep_start = len(messages)
    while keep_start > history_start:
        msg_tokens = max(1, len(_message_text_for_estimate(messages[keep_start - 1])) // 4)
        if recent_tokens and recent_tokens + msg_tokens > keep_tokens:
            break
        recent_tokens += msg_tokens
        keep_start -= 1

    keep_start = _adjust_keep_start_for_tool_pairs(messages, history_start, keep_start)
    if keep_start <= history_start:
        return False

    old_summary = ""
    if summary_idx is not None:
        old_summary = (
            str(messages[summary_idx].get("content", ""))
            .replace(COMPACTION_SUMMARY_PREFIX, "", 1)
            .strip()
        )

    segment = messages[history_start:keep_start]
    compaction_messages = _build_compaction_prompt(
        original_question=_content_to_text(messages[original_user_idx].get("content")),
        old_summary=old_summary,
        segment=segment,
    )
    resp = call_qwen_chat(
        messages=compaction_messages,
        model_name=model,
        tools=None,
        max_tokens=summary_max_tokens,
        temperature=0.0,
        base_url=base_url,
    )
    if resp is None:
        logger.warning("compaction skipped: summarization call failed")
        return False

    summary = ((resp.get("content") or "")
               or (resp.get("reasoning_content") or "")).strip()
    summary = strip_tool_call_blocks(summary)
    if not summary:
        logger.warning("compaction skipped: empty summary")
        return False

    summary_msg = {
        "role": "user",
        "content": (
            f"{COMPACTION_SUMMARY_PREFIX}\n"
            f"Compressed {len(segment)} older messages from this question. "
            "Use this as working memory; the original system instructions and "
            "current question still apply.\n\n"
            f"{summary}"
        ),
    }
    messages[:] = (
        [messages[0], summary_msg, messages[original_user_idx]]
        + messages[keep_start:]
    )
    logger.info(
        "compacted: ~%d -> ~%d tokens, summarized %d messages",
        total_tokens,
        estimate_messages_tokens(messages),
        len(segment),
    )
    return True
