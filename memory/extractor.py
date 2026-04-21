"""
memory/extractor.py
─────────────────────────────────────────────────────────────────────────────
After each conversation turn, ask the LLM to extract any durable facts
(user preferences, stated goals, corrected info) and persist them.
─────────────────────────────────────────────────────────────────────────────
"""

import json
from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm import get_llm
from memory.store import MemoryStore

_llm = get_llm(model="llama-3.1-8b-instant")   # fast small model for extraction

EXTRACT_SYSTEM = """You extract durable facts from a conversation turn.
A "fact" is something the user stated about themselves, their preferences, goals, or corrections.

Examples of facts worth saving:
- User said they prefer Python → {"language_preference": "Python"}
- User corrected a wrong answer → {"correction_note": "X is actually Y"}
- User mentioned their company → {"user_company": "Acme Corp"}

Respond ONLY with a JSON object of key→value pairs.
If there are no notable facts, respond with {}.
Keys should be short snake_case strings. Values should be concise strings."""


def extract_and_save_facts(
    store: MemoryStore,
    topology: str,
    user_msg: str,
    assistant_msg: str,
):
    """
    Non-blocking fact extraction. Silently skips on any error.
    Call this after add_turn() to enrich the semantic memory layer.
    """
    try:
        response = _llm.invoke([
            SystemMessage(content=EXTRACT_SYSTEM),
            HumanMessage(content=f"User: {user_msg}\n\nAssistant: {assistant_msg[:600]}")
        ])
        raw = response.content.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        facts: dict = json.loads(raw)
        for k, v in facts.items():
            if k and v and isinstance(k, str) and isinstance(v, str):
                store.save_fact(k.strip(), v.strip(), source_topology=topology)
    except Exception:
        pass   # fact extraction is best-effort
