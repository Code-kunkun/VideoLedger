"""Chat Completions tool history and media-free transcript records."""

import json
from uuid import uuid4

from .storage import append_jsonl


def function_calls(message):
    """Give each structured call an ID that its tool reply can reuse."""
    return [
        {
            "type": "function",
            "id": call.id or f"call_{uuid4().hex}",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        }
        for call in (message.tool_calls or [])
    ]


def media_metadata(content):
    """Replace image and video attachments with their MIME type and byte count."""
    if not isinstance(content, list):
        return content
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind not in ("video_url", "image_url"):
            parts.append(part)
            continue
        attachment = part.get(kind) or {}
        url = attachment.get("url", "") if isinstance(attachment, dict) else ""
        mime = part.get("mime_type") or ("video/mp4" if kind == "video_url" else "image/jpeg")
        size = part.get("size_bytes")
        if isinstance(url, str) and url.startswith("data:"):
            comma = url.find(",")
            if comma >= 0:
                size = (len(url) - comma - 1) * 3 // 4 - url.endswith("=") - url.endswith("==")
        parts.append({"type": kind, "mime_type": mime, "size_bytes": size})
    return parts


def write_chat_transcript(path, qid, identity, question, choices, gold_letter,
                          is_open_ended, cutoff_label, instruction, messages, model,
                          final_text, n_iters, counts, *, compaction_count=None, error=None):
    turns = []
    for message in messages:
        turn = {k: message[k] for k in ("role", "name", "tool_call_id", "tool_calls") if k in message}
        if "content" in message:
            turn["content"] = media_metadata(message["content"])
        turns.append(turn)
    record = {
        "qid": qid, "video_uid": identity, "question": question, "choices": choices,
        "gold_letter": gold_letter, "is_open_ended": is_open_ended, "cutoff_label": cutoff_label,
        "system_instruction": instruction, "messages": turns, "model": model,
        "final_text": final_text, "n_iters": n_iters,
        **{f"n_{kind}_calls": count for kind, count in counts.items()},
    }
    if compaction_count is not None:
        record["compaction_count"] = compaction_count
    if error:
        record["error"] = error
    append_jsonl(path, record)


def chat_contents(messages):
    """Convert saved chat turns to the viewer's text, tool and media parts."""
    contents = []
    for message in messages:
        role = message.get("role")
        content = media_metadata(message.get("content"))
        if role == "system":
            continue  # The viewer displays system_instruction separately.
        if role == "tool":
            parts = [{"function_response": {"name": message.get("name", ""),
                                             "response": {"result": content}}}]
        elif isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "text":
                    parts.append({"text": part.get("text", "")})
                elif part.get("type") in ("video_url", "image_url"):
                    parts.append({"inline_data": {"mime_type": part["mime_type"],
                                                  "size_bytes": part["size_bytes"]}})
        else:
            parts = [{"text": content}] if content else []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            args = function.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            parts.append({"function_call": {"name": function.get("name", ""), "args": args}})
        contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})
    return contents
