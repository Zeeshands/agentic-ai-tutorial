"""Prometheus metrics for AI model requests."""

import os
import threading
import time
from typing import Any, Dict, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from prometheus_client import Counter, Histogram, start_http_server
from pydantic import PrivateAttr

from src.llm_utils import response_text


AI_REQUESTS = Counter(
    "ai_requests_total",
    "Number of AI provider requests",
    ("component", "model", "operation", "status"),
)
AI_REQUEST_DURATION = Histogram(
    "ai_request_duration_seconds",
    "AI provider request duration in seconds",
    ("component", "model", "operation"),
)
AI_TOKENS = Counter(
    "ai_tokens_total",
    "Number of tokens reported by the AI provider",
    ("component", "model", "type"),
)
AI_EMBEDDING_INPUTS = Counter(
    "ai_embedding_inputs_total",
    "Number of texts submitted for embedding",
    ("component", "model"),
)

_server_lock = threading.Lock()
_metrics_server_started = False


def start_metrics_server() -> None:
    """Start the Prometheus HTTP endpoint once per process."""
    global _metrics_server_started

    with _server_lock:
        if _metrics_server_started:
            return

        port = int(os.getenv("PROMETHEUS_METRICS_PORT", "8000"))
        start_http_server(port, addr="127.0.0.1")
        _metrics_server_started = True


class AIPrometheusCallback(BaseCallbackHandler):
    """Record successful, failed, timed, and tokenized LLM requests."""

    def __init__(self, component: str, model: str):
        self.component = component
        self.model = model
        self._starts: Dict[str, float] = {}
        self._lock = threading.Lock()

    def on_llm_start(self, serialized: Dict[str, Any], prompts: list, *,
                     run_id: Any, **kwargs: Any) -> None:
        with self._lock:
            self._starts[str(run_id)] = time.perf_counter()

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        self._finish_request(str(run_id), "success")
        usage = self._extract_token_usage(response)
        for token_type in ("prompt_tokens", "completion_tokens"):
            if usage.get(token_type) is not None:
                AI_TOKENS.labels(
                    self.component, self.model, token_type.replace("_tokens", "")
                ).inc(usage[token_type])

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self._finish_request(str(run_id), "error")

    def _finish_request(self, run_id: str, status: str) -> None:
        with self._lock:
            started = self._starts.pop(run_id, None)

        AI_REQUESTS.labels(
            self.component, self.model, "chat", status
        ).inc()
        if started is not None:
            AI_REQUEST_DURATION.labels(
                self.component, self.model, "chat"
            ).observe(time.perf_counter() - started)

    @staticmethod
    def _extract_token_usage(response: Any) -> Dict[str, int]:
        """Read token counts from LangChain's standard response metadata."""
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage") or llm_output.get("usage") or {}

        if not usage:
            for generation in getattr(response, "generations", []):
                for item in generation:
                    message = getattr(item, "message", None)
                    usage = getattr(message, "usage_metadata", None) or {}
                    if usage:
                        usage = {
                            "prompt_tokens": usage.get("input_tokens"),
                            "completion_tokens": usage.get("output_tokens"),
                        }
                        break
                if usage:
                    break

        return {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }


class InstrumentedOpenAIEmbeddings(OpenAIEmbeddings):
    """OpenAI embeddings client that records latency and input counts."""

    _metrics_component: str = PrivateAttr()
    _metrics_model: str = PrivateAttr()

    def __init__(self, *, component: str, **kwargs: Any):
        super().__init__(**kwargs)
        self._metrics_component = component
        self._metrics_model = kwargs["model"]

    def embed_documents(self, texts: list, chunk_size: Optional[int] = None) -> list:
        return self._record_embedding(lambda: super(InstrumentedOpenAIEmbeddings, self)
                                      .embed_documents(texts, chunk_size))

    def embed_query(self, text: str) -> list:
        return self._record_embedding(
            lambda: super(InstrumentedOpenAIEmbeddings, self).embed_query(text),
            input_count=1,
        )

    def _record_embedding(self, operation: Any, input_count: Optional[int] = None) -> list:
        started = time.perf_counter()
        status = "success"
        try:
            result = operation()
            AI_EMBEDDING_INPUTS.labels(
                self._metrics_component, self._metrics_model
            ).inc(input_count if input_count is not None else len(result))
            return result
        except Exception:
            status = "error"
            raise
        finally:
            AI_REQUESTS.labels(
                self._metrics_component, self._metrics_model, "embedding", status
            ).inc()
            AI_REQUEST_DURATION.labels(
                self._metrics_component, self._metrics_model, "embedding"
            ).observe(time.perf_counter() - started)


def create_chat_model(component: str, model: str, **kwargs: Any) -> ChatOpenAI:
    """Create an OpenAI chat model with Prometheus callbacks attached."""
    from src.config import config

    return ChatOpenAI(
        model=model,
        api_key=config.api_key,
        base_url=config.base_url or None,
        callbacks=[AIPrometheusCallback(component, model)],
        **kwargs,
    )


def create_embeddings(component: str, model: str) -> InstrumentedOpenAIEmbeddings:
    """Create an instrumented OpenAI embeddings client."""
    from src.config import config

    return InstrumentedOpenAIEmbeddings(
        component=component,
        model=model,
        api_key=config.api_key,
        base_url=config.base_url or None,
    )
