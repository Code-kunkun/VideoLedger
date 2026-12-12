"""OpenAI-compatible Qwen client for a user-selected inference server."""

import logging
import os
import threading

from openai import DefaultHttpxClient, OpenAI, OpenAIError

from videoledger.transcripts import function_calls

DEFAULT_MODEL = os.environ.get("QWEN_MODEL") or "Qwen/Qwen3.6-27B"
_local = threading.local()
logger = logging.getLogger(__name__)


def get_client(base_url=None):
    url = base_url or os.environ.get("QWEN_BASE_URL") or "http://127.0.0.1:8000/v1"
    if getattr(_local, "url", None) != url:
        if hasattr(_local, "client"):
            _local.client.close()
        _local.client = OpenAI(
            base_url=url, api_key=os.environ.get("QWEN_API_KEY") or "local",
            organization="", project="", timeout=600.0, max_retries=2,
            http_client=DefaultHttpxClient(trust_env=False),
        )
        _local.url = url
    return _local.client


def call_qwen_chat(messages, model_name=DEFAULT_MODEL, *, tools=None, max_tokens=4096,
                   temperature=0.0, extra_body=None, base_url=None):
    params = {"model": model_name, "messages": messages,
              "temperature": temperature, "max_tokens": max_tokens}
    if tools:
        params.update(tools=tools, tool_choice="auto")
    if extra_body:
        params["extra_body"] = extra_body
    try:
        result = get_client(base_url).chat.completions.create(**params)
    except OpenAIError as exc:
        logger.warning("Qwen request failed (%s, status %s).", type(exc).__name__,
                       getattr(exc, "status_code", "unknown"))
        return None
    if not result.choices:
        return None
    message = result.choices[0].message
    return {"content": (message.content or "").strip(),
            "reasoning_content": (getattr(message, "reasoning_content", None)
                                  or getattr(message, "reasoning", None) or "").strip(),
            "tool_calls": function_calls(message)}
