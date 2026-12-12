"""Qwen native tool blocks and multiple-choice answer extraction."""

import re
from typing import Any, Dict, List, Optional, Union
from videoledger.utils import index_to_letter


def valid_letters_from_options(options: Union[Dict[str, Any], List[Any]]) -> str:
    """Return the row's valid letters as an uppercase contiguous string.

    Accepts either:
      - {'A': '...', 'B': '...', 'C': '...'} -> 'ABC'
      - ['c0', 'c1', 'c2', 'c3']             -> 'ABCD'
    """
    if isinstance(options, dict):
        keys = sorted({str(k).upper() for k in options.keys() if k})
        return "".join(k for k in keys if len(k) == 1 and "A" <= k <= "Z")
    if isinstance(options, list):
        return "".join(index_to_letter(i) for i in range(len(options)))
    return ""


def format_letter_list(valid: str) -> str:
    """'ABCDEF' -> 'A, B, C, D, E, or F'."""
    letters = list(valid)
    if not letters:
        return "the chosen letter"
    if len(letters) == 1:
        return letters[0]
    if len(letters) == 2:
        return f"{letters[0]} or {letters[1]}"
    return ", ".join(letters[:-1]) + f", or {letters[-1]}"


_TOOL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def strip_tool_call_blocks(text: str) -> str:
    """Strip Qwen-style <tool_call>...</tool_call> blocks before letter extraction."""
    return _TOOL_BLOCK_RE.sub("", text or "").strip()


def keep_only_tool_call_blocks(text: str) -> str:
    """Return only the `<tool_call>...</tool_call>` blocks concatenated by
    newlines, dropping any surrounding prose. Inverse of
    `strip_tool_call_blocks`.

    Used to scrub the pre-tool-call "preamble" — long stretches of natural-
    language reasoning Qwen sometimes emits before a tool_call without
    wrapping it in <think>...</think>. Feeding that preamble back into
    `messages` inflates the KV-cache and lets the model condition on its
    own half-baked musings; keeping only the structured blocks avoids that
    while still preserving the tool call verbatim for the next turn.

    Multiple `<tool_call>` blocks in one turn are handled by the non-greedy
    `.*?` in `_TOOL_BLOCK_RE`. Returns "" if no complete block is found —
    callers should fall back to the original text on empty result to
    handle malformed / unclosed tags.
    """
    if not text:
        return ""
    return "\n".join(m.group(0) for m in _TOOL_BLOCK_RE.finditer(text))


def extract_final_letter(text: str, valid: Optional[str] = None) -> Optional[str]:
    """Best-effort final-letter extraction.

    Strategy (in order):
      1. Strip <tool_call> blocks.
      2. If the LAST non-empty line is JUST a letter (with optional `.`/`)`/
         leading `(`), return it. This is the prompt-enforced format.
      3. Otherwise, scan for the LAST "answer is X" / "answer: X" pattern.
      4. Otherwise, return the LAST standalone valid letter anywhere in text.

    Steps 2-4 are stricter than `extract_choice_letter` to avoid matching the
    leading 'A' of words like "Answer:" / "After".
    """
    if not text:
        return None
    clean = strip_tool_call_blocks(text)
    if not clean:
        return None
    valid_str = (valid or "ABCD").upper()
    pat_class = valid_str + valid_str.lower()

    # 1. Whole-line letter
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if lines:
        line_re = re.compile(rf"^\(?([{pat_class}])[\.\)\]]?\s*$")
        m = line_re.match(lines[-1])
        if m:
            return m.group(1).upper()

    # 2. "Answer: X" / "answer is X" — take the last match
    answer_re = re.compile(
        rf"answer[\s:\-]+(?:is\s+)?\(?([{pat_class}])\)?",
        re.IGNORECASE,
    )
    matches = list(answer_re.finditer(clean))
    if matches:
        return matches[-1].group(1).upper()

    # 3. Last standalone letter
    word_re = re.compile(rf"\b([{pat_class}])\b")
    matches = list(word_re.finditer(clean))
    if matches:
        return matches[-1].group(1).upper()

    return None
