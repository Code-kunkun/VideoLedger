"""Public OpenAI Chat Completions client for GPT evaluation."""

import logging

from openai import BadRequestError, OpenAIError

from videoledger.transcripts import function_calls
from videoledger.utils import get_openai_client

logger = logging.getLogger(__name__)


class ContentPolicyError(Exception):
    """The provider declined content in this turn."""


def call_gpt_chat(messages, model_name, *, tools=None, tool_choice=None,
                  max_tokens=4096, temperature=None, reasoning_effort=None):
    params = {"model": model_name, "messages": messages, "max_completion_tokens": max_tokens}
    if tools:
        params.update(tools=tools, tool_choice=tool_choice or "auto")
    if temperature is not None:
        params["temperature"] = temperature
    if reasoning_effort is not None:
        params["reasoning_effort"] = reasoning_effort
    try:
        result = get_openai_client().chat.completions.create(**params)
    except BadRequestError as exc:
        if exc.code in ("content_policy_violation", "content_filter"):
            raise ContentPolicyError("The provider declined this content.") from None
        logger.warning("GPT rejected the request (HTTP %s).", exc.status_code)
        return None
    except OpenAIError as exc:
        logger.warning("GPT request failed (%s, status %s).", type(exc).__name__,
                       getattr(exc, "status_code", "unknown"))
        return None
    if not result.choices:
        return None
    choice = result.choices[0]
    if choice.finish_reason == "content_filter":
        raise ContentPolicyError("The provider declined this content.")
    return {"content": choice.message.content, "tool_calls": function_calls(choice.message)}
