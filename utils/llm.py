"""
utils/llm.py
Groq LLM factory — single place to configure the model.
"""

from langchain_groq import ChatGroq


def get_llm(model: str = "llama-3.3-70b-versatile", temperature: float = 0.0) -> ChatGroq:
    """Return a configured Groq LLM instance."""
    return ChatGroq(model=model, temperature=temperature)
