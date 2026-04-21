"""
graphs/sequential.py
─────────────────────────────────────────────────────────────────────────────
Topology 1: Sequential Chain  (memory-aware)

  [START] → planner → executor → reviewer → [END]

memory_context (prior turns + facts) is injected before invocation.
─────────────────────────────────────────────────────────────────────────────
"""

from typing import TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from utils.llm import get_llm

llm = get_llm()


# ── State ─────────────────────────────────────────────────────────────────
class SequentialState(TypedDict):
    user_input: str
    memory_context: str   # injected from MemoryStore before invocation
    plan: str
    execution: str
    review: str
    final_answer: str


# ── Nodes ─────────────────────────────────────────────────────────────────
def planner(state: SequentialState) -> dict:
    mem = state.get("memory_context", "")
    system = "You are a planning assistant. Given a task, create a concise numbered plan (3-5 steps)."
    if mem:
        system += f"\n\n{mem}"
    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=f"Task: {state['user_input']}")
    ])
    return {"plan": response.content}


def executor(state: SequentialState) -> dict:
    response = llm.invoke([
        SystemMessage(content="You are an execution assistant. Given a plan, produce a detailed draft answer."),
        HumanMessage(content=f"Original task: {state['user_input']}\n\nPlan:\n{state['plan']}")
    ])
    return {"execution": response.content}


def reviewer(state: SequentialState) -> dict:
    response = llm.invoke([
        SystemMessage(content=(
            "You are a reviewer. Check the draft for accuracy and clarity, "
            "then output only the final polished answer."
        )),
        HumanMessage(content=(
            f"Original task: {state['user_input']}\n\n"
            f"Draft:\n{state['execution']}"
        ))
    ])
    return {"final_answer": response.content}


# ── Graph ─────────────────────────────────────────────────────────────────
def build_sequential_graph():
    builder = StateGraph(SequentialState)
    builder.add_node("planner", planner)
    builder.add_node("executor", executor)
    builder.add_node("reviewer", reviewer)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "reviewer")
    builder.add_edge("reviewer", END)
    return builder.compile()


graph = build_sequential_graph()
