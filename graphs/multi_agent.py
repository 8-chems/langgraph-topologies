"""
graphs/multi_agent.py
─────────────────────────────────────────────────────────────────────────────
Topology 5: Multi-Agent Network (peer-to-peer)

Agents can hand off to each other directly via a shared message bus.
Each agent decides independently whether to continue or hand off.

  [START] → analyst → (hand off to) → summarizer ↔ fact_checker → [END]

─────────────────────────────────────────────────────────────────────────────
"""

from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from utils.llm import get_llm
import json

llm = get_llm()

AGENT_NAMES = ["analyst", "summarizer", "fact_checker"]


# ── State ─────────────────────────────────────────────────────────────────
class MultiAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    next_agent: str
    hop_count: int
    final_output: str


# ── Agent factory ─────────────────────────────────────────────────────────
def _make_agent(name: str, system_prompt: str, can_handoff_to: list[str]):
    handoff_options = ", ".join(f'"{a}"' for a in can_handoff_to) + ', "DONE"'

    def agent_fn(state: MultiAgentState) -> dict:
        history = state["messages"]
        hop_count = state.get("hop_count", 0) + 1

        # Hard cap to prevent infinite loops
        if hop_count > 8:
            return {"next_agent": "DONE", "hop_count": hop_count, "final_output": "Max hops reached."}

        full_system = (
            f"{system_prompt}\n\n"
            f"You are agent '{name}'. After completing your work, decide who should act next.\n"
            f"Respond in JSON: {{\"output\": \"your analysis here\", \"next\": <one of {handoff_options}>}}\n"
            "Only output JSON."
        )

        response = llm.invoke([SystemMessage(content=full_system)] + history)

        try:
            data = json.loads(response.content.strip())
            output = data.get("output", response.content)
            next_agent = data.get("next", "DONE")
        except Exception:
            output = response.content
            next_agent = "DONE"

        final_output = output if next_agent == "DONE" else state.get("final_output", "")

        return {
            "messages": [AIMessage(content=f"[{name}] {output}")],
            "next_agent": next_agent,
            "hop_count": hop_count,
            "final_output": final_output,
        }

    agent_fn.__name__ = name
    return agent_fn


# Build agents
analyst = _make_agent(
    "analyst",
    "You analyze the input: identify key themes, questions, and structure. Be detailed.",
    can_handoff_to=["summarizer", "fact_checker"]
)

summarizer = _make_agent(
    "summarizer",
    "You create concise, clear summaries of the analysis provided. Highlight main points.",
    can_handoff_to=["fact_checker"]
)

fact_checker = _make_agent(
    "fact_checker",
    "You verify claims and flag potential inaccuracies. Mark uncertain items with [UNCERTAIN].",
    can_handoff_to=["summarizer"]
)


# ── Routing ───────────────────────────────────────────────────────────────
def route_next_agent(state: MultiAgentState) -> str:
    next_a = state.get("next_agent", "DONE")
    if next_a in AGENT_NAMES:
        return next_a
    return END


# ── Graph ─────────────────────────────────────────────────────────────────
def build_multi_agent_graph():
    builder = StateGraph(MultiAgentState)

    builder.add_node("analyst", analyst)
    builder.add_node("summarizer", summarizer)
    builder.add_node("fact_checker", fact_checker)

    builder.add_edge(START, "analyst")

    for agent_name in AGENT_NAMES:
        builder.add_conditional_edges(agent_name, route_next_agent)

    return builder.compile()


graph = build_multi_agent_graph()
