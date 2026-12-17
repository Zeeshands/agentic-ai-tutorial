"""Utilities for handling LLM response values."""

from typing import Any


def response_text(response: Any) -> str:
    """Return displayable text from either a LangChain message or plain text."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or isinstance(block, dict)
        )
    return str(content)
