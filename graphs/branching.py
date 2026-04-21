"""
graphs/branching.py
─────────────────────────────────────────────────────────────────────────────
Topology 3: Branching / Router

                    ┌→ math_branch ──┐
  [START] → router ─┼→ text_branch ──┼→ formatter → [END]
                    └→ general_branch┘

A router LLM classifies the input, then the matching specialist handles it.
All branches merge back into a single formatter node.
─────────────────────────────────────────────────────────────────────────────
"""

from typing import TypedDict, Literal
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from utils.llm import get_llm

llm = get_llm()


# ── State ─────────────────────────────────────────────────────────────────
class BranchingState(TypedDict):
    user_input: str
    route: str          # "math" | "text" | "general"
    branch_output: str
    final_answer: str


# ── Router ────────────────────────────────────────────────────────────────
def router(state: BranchingState) -> dict:
    """Classify the input and decide which specialist to route to."""
    response = llm.invoke([
        SystemMessage(content=(
            "Classify the user input into exactly one category.\n"
            "Reply with ONLY one word: 'math', 'text', or 'general'.\n"
            "- math: calculations, numbers, equations\n"
            "- text: writing, editing, summarizing, transforming text\n"
            "- general: everything else"
        )),
        HumanMessage(content=state["user_input"])
    ])
    route = response.content.strip().lower()
    if route not in ("math", "text", "general"):
        route = "general"
    return {"route": route}


def route_decision(state: BranchingState) -> Literal["math_branch", "text_branch", "general_branch"]:
    """Conditional edge: return the node name based on route."""
    return f"{state['route']}_branch"


# ── Specialist branches ───────────────────────────────────────────────────
def math_branch(state: BranchingState) -> dict:
    response = llm.invoke([
        SystemMessage(content="You are a math expert. Solve the problem step-by-step, showing all working."),
        HumanMessage(content=state["user_input"])
    ])
    return {"branch_output": response.content}


def text_branch(state: BranchingState) -> dict:
    response = llm.invoke([
        SystemMessage(content="You are a writing/text expert. Help with the text task in detail."),
        HumanMessage(content=state["user_input"])
    ])
    return {"branch_output": response.content}


def general_branch(state: BranchingState) -> dict:
    response = llm.invoke([
        SystemMessage(content="You are a knowledgeable general assistant. Answer thoroughly."),
        HumanMessage(content=state["user_input"])
    ])
    return {"branch_output": response.content}


# ── Merge / Formatter ─────────────────────────────────────────────────────
def formatter(state: BranchingState) -> dict:
    response = llm.invoke([
        SystemMessage(content=(
            "You are a formatting assistant. Polish the answer below for clarity and presentation. "
            f"It came from the '{state['route']}' specialist."
        )),
        HumanMessage(content=state["branch_output"])
    ])
    return {"final_answer": response.content}


# ── Graph ─────────────────────────────────────────────────────────────────
def build_branching_graph():
    builder = StateGraph(BranchingState)

    builder.add_node("router", router)
    builder.add_node("math_branch", math_branch)
    builder.add_node("text_branch", text_branch)
    builder.add_node("general_branch", general_branch)
    builder.add_node("formatter", formatter)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_decision)

    # All branches merge into formatter
    builder.add_edge("math_branch", "formatter")
    builder.add_edge("text_branch", "formatter")
    builder.add_edge("general_branch", "formatter")
    builder.add_edge("formatter", END)

    return builder.compile()


graph = build_branching_graph()
