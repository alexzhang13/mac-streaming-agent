import pytest

from tests.tiny import tiny_llm as build_tiny_llm


@pytest.fixture(scope="session")
def tiny_llm():
    llm = build_tiny_llm()
    if llm is None:
        pytest.skip("the Qwen3.5 tokenizer is not in the Hugging Face cache")
    return llm
