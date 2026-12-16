#!/usr/bin/env python3
"""Test OpenAI configuration and integrations."""

import os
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
    except Exception as e:
        print(f"❌ OpenAI chat test failed: {e}")
        return False

def test_embeddings():
    """Test OpenAI embeddings"""
    print("\nTesting OpenAI embeddings...")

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

    except Exception as e:
        print(f"❌ OpenAI embeddings test failed: {e}")
        return False

def main():
    print("=" * 60)
    print("🧪 OpenAI Integration Test")
    print("=" * 60)

    sys.path.insert(0, ".")
    from src.config import config
    if not config.validate():
        print("Set OPENAI_API_KEY in .env or your shell.")
        sys.exit(1)

    tests = [
        test_chat,
        test_embeddings
    ]

    results = []
    for test in tests:
        results.append(test())

    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)

    if all(results):
        print("✅ All tests passed! OpenAI is working correctly.")
        print("\nYou can run the app with: python run.py")
    else:
        print("❌ Some tests failed. Please fix the issues above.")
        print("\nCommon fixes:")

if __name__ == "__main__":
    main()
