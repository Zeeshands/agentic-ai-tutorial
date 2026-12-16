#!/usr/bin/env python3
"""Test OpenAI configuration and integrations."""

import sys


def test_chat():
    """Test an OpenAI chat model."""
    try:
        from langchain_openai import ChatOpenAI
        from src.config import config

        llm = ChatOpenAI(
            model=config.reasoning_model,
            api_key=config.api_key,
            base_url=config.base_url or None,
        )
        response = llm.invoke("What is 2+2?")
        print(f"✅ OpenAI chat: {str(response.content)[:100]}...")
        return True
    except Exception as exc:
        print(f"❌ OpenAI chat test failed: {exc}")
        return False


def test_embeddings():
    """Test OpenAI embeddings."""
    try:
        from langchain_openai import OpenAIEmbeddings
        from src.config import config

        embeddings = OpenAIEmbeddings(
            model=config.embedding_model,
            api_key=config.api_key,
            base_url=config.base_url or None,
        )
        result = embeddings.embed_query("test text")
        print(f"✅ OpenAI embedding generated: {len(result)} dimensions")
        return True
    except Exception as exc:
        print(f"❌ OpenAI embeddings test failed: {exc}")
        return False


def main():
    sys.path.insert(0, ".")
    print("=" * 60)
    print("🧪 OpenAI Integration Test")
    print("=" * 60)

    from src.config import config
    if not config.validate():
        print("Set OPENAI_API_KEY in .env or your shell.")
        return 1

    results = [test_chat(), test_embeddings()]
    if all(results):
        print("✅ All tests passed!")
        return 0
    print("❌ One or more tests failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
