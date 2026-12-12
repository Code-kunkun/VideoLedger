"""Gemini client and shared evaluation utilities."""

import threading
from google import genai
from google.genai import types

from videoledger.utils import (
    require_api_key,
    truncate_for_model,
    index_to_letter,
    choices_letter_map,
    extract_choice_letter,
    extract_final_letter,
    JsonlCheckpoint,
    judge_answer,
    egolife_query_time_to_int,
    egolife_query_time_to_label,
    egolife_qt_to_int_robust,
    egolife_qt_to_label_robust,
    parse_egomemreason_query_time,
    parse_m3robot_timestamp,
    filter_markdown_by_cutoff,
    TOOL_OUTPUT_MAX_LINES, TOOL_OUTPUT_MAX_BYTES, JUDGE_SYSTEM_PROMPT,
    get_openai_client as get_judge_client,
)

__all__ = [
    "JUDGE_SYSTEM_PROMPT", "JsonlCheckpoint", "TOOL_OUTPUT_MAX_BYTES",
    "TOOL_OUTPUT_MAX_LINES", "choices_letter_map", "egolife_qt_to_int_robust",
    "egolife_qt_to_label_robust", "egolife_query_time_to_int", "egolife_query_time_to_label",
    "extract_choice_letter", "extract_final_letter", "filter_markdown_by_cutoff",
    "get_client", "get_judge_client", "index_to_letter", "judge_answer",
    "parse_egomemreason_query_time", "parse_m3robot_timestamp", "require_api_key",
    "truncate_for_model",
]

_thread_local = threading.local()


def get_client() -> genai.Client:
    """Reuse one public Gemini API client per worker thread."""
    if not hasattr(_thread_local, "client"):
        _thread_local.client = genai.Client(
            vertexai=False,
            api_key=require_api_key("GEMINI_API_KEY"),
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
                timeout=600_000,
            ),
        )
    return _thread_local.client
