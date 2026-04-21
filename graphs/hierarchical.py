"""
graphs/hierarchical.py
─────────────────────────────────────────────────────────────────────────────
Topology 6: Hierarchical Teams

  [START] → top_supervisor
                ├→ research_supervisor → [researcher_a, researcher_b] → research_supervisor
                └→ content_supervisor  → [writer, editor]             → content_supervisor
            → top_supervisor → [END]

Two sub-teams each managed by a sub-supervisor, all overseen by a top-level supervisor.
─────────────────────────────────────────────────────────────────────────────
"""

from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from utils.llm import get_llm
import json

llm = get_llm()


# ── State ─────────────────────────────────────────────────────────────────
class HierarchicalState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    top_next: str                    # next sub-team or FINISH
    research_next: str               # next research worker or DONE
    content_next: str                # next content worker or DONE
    research_outputs: dict
    content_outputs: dict
    iteration: int


# ── Top-level supervisor ──────────────────────────────────────────────────
TOP_SYSTEM = """You are the top-level supervisor overseeing two teams:
- research_team: handles research, fact-finding, information gathering
- content_team: handles writing, editing, and final content production

Decide which team should work next, or 'FINISH' if the task is complete.
Research should typically happen before content creation.

Respond only with JSON: {"next": "research_team"} or {"next": "content_team"} or {"next": "FINISH"}"""


def top_supervisor(state: HierarchicalState) -> dict:
    iteration = state.get("iteration", 0) + 1
    if iteration > 6:
        return {"top_next": "FINISH", "iteration": iteration}

    research_done = bool(state.get("research_outputs"))
    content_done = bool(state.get("content_outputs"))

    context_parts = []
    if research_done:
        context_parts.append(f"Research team has completed: {list(state['research_outputs'].keys())}")
    if content_done:
        context_parts.append(f"Content team has completed: {list(state['content_outputs'].keys())}")

    messages = [SystemMessage(content=TOP_SYSTEM)] + state["messages"]
    if context_parts:
        messages.append(HumanMessage(content="Status: " + "; ".join(context_parts)))

    response = llm.invoke(messages)
    try:
        data = json.loads(response.content.strip())
        next_val = data.get("next", "FINISH")
    except Exception:
        next_val = "content_team" if research_done else "research_team"

    return {
        "top_next": next_val,
        "iteration": iteration,
        "messages": [AIMessage(content=f"[top_supervisor] → routing to: {next_val}")]
    }


def route_top(state: HierarchicalState) -> str:
    n = state.get("top_next", "FINISH")
    if n in ("research_team", "content_team"):
        return n
    return END


# ── Research sub-supervisor ───────────────────────────────────────────────
RESEARCH_SYSTEM = """You manage the research team:
- researcher_a: primary researcher (deep dives)
- researcher_b: secondary researcher (breadth, cross-references)

Pick who should work next, or 'DONE' when research is complete.
Respond only with JSON: {"next": "researcher_a"} or {"next": "researcher_b"} or {"next": "DONE"}"""


def research_supervisor(state: HierarchicalState) -> dict:
    r_outputs = state.get("research_outputs", {})
    if len(r_outputs) >= 2:
        return {"research_next": "DONE"}

    context = f"Research done so far: {list(r_outputs.keys())}" if r_outputs else "No research yet."
    messages = [SystemMessage(content=RESEARCH_SYSTEM)] + state["messages"]
    messages.append(HumanMessage(content=context))

    response = llm.invoke(messages)
    try:
        data = json.loads(response.content.strip())
        next_val = data.get("next", "DONE")
    except Exception:
        next_val = "researcher_b" if "researcher_a" in r_outputs else "researcher_a"

    return {
        "research_next": next_val,
        "messages": [AIMessage(content=f"[research_supervisor] → {next_val}")]
    }


def route_research(state: HierarchicalState) -> str:
    n = state.get("research_next", "DONE")
    return n if n in ("researcher_a", "researcher_b") else "top_supervisor"


# ── Content sub-supervisor ────────────────────────────────────────────────
CONTENT_SYSTEM = """You manage the content team:
- writer: creates the initial draft
- editor: polishes and finalizes the draft

Pick who should work next, or 'DONE' when content is complete.
Respond only with JSON: {"next": "writer"} or {"next": "editor"} or {"next": "DONE"}"""


def content_supervisor(state: HierarchicalState) -> dict:
    c_outputs = state.get("content_outputs", {})
    if len(c_outputs) >= 2:
        return {"content_next": "DONE"}

    context = f"Content done so far: {list(c_outputs.keys())}" if c_outputs else "No content yet."
    messages = [SystemMessage(content=CONTENT_SYSTEM)] + state["messages"]
    messages.append(HumanMessage(content=context))

    response = llm.invoke(messages)
    try:
        data = json.loads(response.content.strip())
        next_val = data.get("next", "DONE")
    except Exception:
        next_val = "editor" if "writer" in c_outputs else "writer"

    return {
        "content_next": next_val,
        "messages": [AIMessage(content=f"[content_supervisor] → {next_val}")]
    }


def route_content(state: HierarchicalState) -> str:
    n = state.get("content_next", "DONE")
    return n if n in ("writer", "editor") else "top_supervisor"


# ── Leaf workers ──────────────────────────────────────────────────────────
def _get_task(messages):
    for m in messages:
        if isinstance(m, HumanMessage):
            return m.content
    return "the given task"


def researcher_a(state: HierarchicalState) -> dict:
    task = _get_task(state["messages"])
    response = llm.invoke([
        SystemMessage(content="You are Researcher A. Provide a deep, detailed analysis with key facts and data."),
        HumanMessage(content=task)
    ])
    outputs = dict(state.get("research_outputs", {}))
    outputs["researcher_a"] = response.content
    return {
        "research_outputs": outputs,
        "messages": [AIMessage(content=f"[researcher_a]: {response.content[:200]}...")]
    }


def researcher_b(state: HierarchicalState) -> dict:
    task = _get_task(state["messages"])
    prior = state.get("research_outputs", {}).get("researcher_a", "")
    response = llm.invoke([
        SystemMessage(content="You are Researcher B. Complement the prior research with broader context and cross-references."),
        HumanMessage(content=f"Task: {task}\n\nPrior research:\n{prior[:500]}")
    ])
    outputs = dict(state.get("research_outputs", {}))
    outputs["researcher_b"] = response.content
    return {
        "research_outputs": outputs,
        "messages": [AIMessage(content=f"[researcher_b]: {response.content[:200]}...")]
    }


def writer(state: HierarchicalState) -> dict:
    task = _get_task(state["messages"])
    research = "\n\n".join(
        f"--- {k} ---\n{v}"
        for k, v in state.get("research_outputs", {}).items()
    ) or "No research provided."
    response = llm.invoke([
        SystemMessage(content="You are a writer. Use the research to write a comprehensive, well-structured response."),
        HumanMessage(content=f"Task: {task}\n\nResearch:\n{research[:1000]}")
    ])
    outputs = dict(state.get("content_outputs", {}))
    outputs["writer"] = response.content
    return {
        "content_outputs": outputs,
        "messages": [AIMessage(content=f"[writer]: {response.content[:200]}...")]
    }


def editor(state: HierarchicalState) -> dict:
    draft = state.get("content_outputs", {}).get("writer", "No draft.")
    response = llm.invoke([
        SystemMessage(content="You are an editor. Polish the draft: improve clarity, fix grammar, ensure flow. Output the final version."),
        HumanMessage(content=f"Draft:\n{draft}")
    ])
    outputs = dict(state.get("content_outputs", {}))
    outputs["editor"] = response.content
    return {
        "content_outputs": outputs,
        "messages": [AIMessage(content=f"[editor] Final version ready.")]
    }


# ── Graph ─────────────────────────────────────────────────────────────────
def build_hierarchical_graph():
    builder = StateGraph(HierarchicalState)

    builder.add_node("top_supervisor", top_supervisor)
    builder.add_node("research_supervisor", research_supervisor)
    builder.add_node("content_supervisor", content_supervisor)
    builder.add_node("researcher_a", researcher_a)
    builder.add_node("researcher_b", researcher_b)
    builder.add_node("writer", writer)
    builder.add_node("editor", editor)

    builder.add_edge(START, "top_supervisor")
    builder.add_conditional_edges("top_supervisor", route_top)

    # Research sub-graph
    builder.add_conditional_edges("research_supervisor", route_research)
    builder.add_edge("researcher_a", "research_supervisor")
    builder.add_edge("researcher_b", "research_supervisor")

    # Content sub-graph
    builder.add_conditional_edges("content_supervisor", route_content)
    builder.add_edge("writer", "content_supervisor")
    builder.add_edge("editor", "content_supervisor")

    return builder.compile()


graph = build_hierarchical_graph()
