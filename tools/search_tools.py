"""
tools/search_tools.py
Reusable tools available to all topology graphs.
"""

import os
from langchain_core.tools import tool


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression. Input must be a valid Python expression (e.g. '2 + 2 * 10')."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


@tool
def word_counter(text: str) -> str:
    """Count the number of words and characters in the given text."""
    words = len(text.split())
    chars = len(text)
    return f"Words: {words}, Characters: {chars}"


@tool
def summarizer_tool(text: str) -> str:
    """Return a short summary hint for a long text (first 200 chars + word count)."""
    preview = text[:200] + ("..." if len(text) > 200 else "")
    words = len(text.split())
    return f"[Preview] {preview}\n[Total words: {words}]"


@tool
def text_transformer(text: str, mode: str = "upper") -> str:
    """Transform text. mode can be 'upper', 'lower', 'title', or 'reverse'."""
    modes = {
        "upper": text.upper(),
        "lower": text.lower(),
        "title": text.title(),
        "reverse": text[::-1],
    }
    if mode not in modes:
        return f"Unknown mode '{mode}'. Choose from: upper, lower, title, reverse."
    return modes[mode]


# Web search — only active when TAVILY_API_KEY is set
def get_search_tool():
    if os.getenv("TAVILY_API_KEY"):
        try:
            from langchain_community.tools.tavily_search import TavilySearchResults
            return TavilySearchResults(max_results=3)
        except ImportError:
            pass
    return None


ALL_TOOLS = [calculator, word_counter, summarizer_tool, text_transformer]
search_tool = get_search_tool()
if search_tool:
    ALL_TOOLS.append(search_tool)
