"""LLM call abstraction using the Anthropic SDK."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import anthropic

import config

logger = logging.getLogger(__name__)

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def call_llm(
    prompt: str,
    model: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> str:
    """Send a prompt to Claude and return the text response.

    Args:
        prompt: The user message to send.
        model: Model ID. Defaults to config.MODEL_NAME.
        max_tokens: Maximum response tokens.
        temperature: Sampling temperature (0.0 for deterministic).
        max_retries: Number of retries on transient errors.
    """
    client = _get_client()
    model = model or config.MODEL_NAME

    for attempt in range(max_retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text
        except anthropic.RateLimitError:
            wait = 2 ** attempt * 5
            logger.warning("Rate limited, retrying in %ds (attempt %d/%d)", wait, attempt + 1, max_retries)
            time.sleep(wait)
        except anthropic.APIStatusError as e:
            if e.status_code >= 500 and attempt < max_retries - 1:
                wait = 2 ** attempt * 2
                logger.warning("API error %d, retrying in %ds", e.status_code, wait)
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"LLM call failed after {max_retries} retries")


def call_llm_json(
    prompt: str,
    model: str | None = None,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Call LLM and parse response as JSON.

    Extracts JSON from the response even if wrapped in markdown code fences.
    """
    raw = call_llm(prompt, model=model, max_tokens=max_tokens)

    # Try to extract JSON from code fences
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (fences)
        json_lines = []
        in_fence = False
        for line in lines:
            if line.strip().startswith("```") and not in_fence:
                in_fence = True
                continue
            if line.strip() == "```" and in_fence:
                break
            if in_fence:
                json_lines.append(line)
        text = "\n".join(json_lines)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        logger.warning("Failed to parse JSON from LLM response: %s...", raw[:200])
        return {}
