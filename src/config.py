"""Configuration for OpenAI-based Financial Agent."""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Literal
from enum import Enum

from dotenv import load_dotenv

load_dotenv()


class OpenAIModel(Enum):
    """Common OpenAI models used by the tutorial."""
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_4O = "gpt-4o"
    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_1 = "gpt-4.1"
    TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"

@dataclass
class OpenAIConfig:
    """Configuration for OpenAI-based agents."""

    api_key: str = os.getenv("OPENAI_API_KEY", "")
    base_url: str = os.getenv("OPENAI_BASE_URL", "")

    # Model selection - task-specific models
    reasoning_model: str = os.getenv("REASONING_MODEL", OpenAIModel.GPT_4O_MINI.value)
    analysis_model: str = os.getenv("ANALYSIS_MODEL", OpenAIModel.GPT_4O_MINI.value)
    coding_model: str = os.getenv("CODING_MODEL", OpenAIModel.GPT_4O_MINI.value)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", OpenAIModel.TEXT_EMBEDDING_3_SMALL.value)

    # Model parameters
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048

    # RAG configuration
    chunk_size: int = 512
    chunk_overlap: int = 50
    similarity_top_k: int = 5

    # Vector store settings
    vector_store_type: Literal["chroma", "faiss", "qdrant"] = "chroma"
    persist_directory: str = "./data/vector_store"

    # ReAct configuration
    max_reasoning_steps: int = 10
    enable_reasoning_trace: bool = True

    # Tool configuration (MCP-style)
    available_tools: List[str] = field(default_factory=lambda: [
        "web_search",
        "calculator",
        "code_interpreter",
        "file_reader",
        "sql_query",
        "api_caller"
    ])

    # Memory configuration
    memory_type: Literal["buffer", "summary", "kg"] = "buffer"
    max_memory_tokens: int = 2000

    # Logging and debugging
    verbose: bool = True
    log_level: str = "INFO"
    save_traces: bool = True
    trace_dir: str = "./data/traces"

    def get_model_config(self, task: str = "default") -> Dict[str, Any]:
        """Get model configuration for specific task"""
        model_map = {
            "reasoning": self.reasoning_model,
            "analysis": self.analysis_model,
            "coding": self.coding_model,
            "default": self.reasoning_model
        }
        return {
            "model": model_map.get(task, self.reasoning_model),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }

    def validate(self) -> bool:
        """Validate that an OpenAI API key is configured."""
        if not self.api_key or self.api_key in {"your_key_here", "your-api-key"}:
            print("OpenAI validation failed: OPENAI_API_KEY is not set")
            return False
        return True

# Global config instance
config = OpenAIConfig()

# Educational helpers
def list_available_models():
    """List the configured OpenAI chat and embedding models."""
    return [
        config.reasoning_model,
        config.analysis_model,
        config.coding_model,
        config.embedding_model,
    ]

def pull_required_models():
    """No-op retained for tutorial compatibility; OpenAI models need no download."""
    return True
