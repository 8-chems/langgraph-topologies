"""
graphs/supervisor.py
─────────────────────────────────────────────────────────────────────────────
Topology 4: Supervisor (man-in-the-middle)

                   ┌→ researcher ──┐
  [START] → supervisor ─┼→ writer ──────┼→ supervisor → ... → [END]
                   └→ critic ─────┘

The supervisor LLM decides which worker to invoke next (or FINISH).
Workers report back to the supervisor, which aggregates and decides.
─────────────────────────────────────────────────────────────────────────────
"""

from typing import TypedDict, Literal, Annotated
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from utils.llm import get_llm
import json

llm = get_llm()

WORKERS = ["researcher", "writer", "critic"]
WorkerName = Literal["researcher", "writer", "critic", "FINISH"]


# ── State ─────────────────────────────────────────────────────────────────
class SupervisorState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    next_worker: str
    worker_outputs: dict   # { worker_name: output_text }
    iteration: int


# ── Supervisor ────────────────────────────────────────────────────────────
SUPERVISOR_SYSTEM = """You are a supervisor managing a team of workers:
- researcher: gathers facts and information on the topic
- writer: drafts content based on research
- critic: reviews and improves the draft

Given the conversation history and worker outputs so far, decide which worker 
should act next, OR reply 'FINISH' if the task is complete.

Respond with a JSON object like: {{"next": "researcher"}} or {{"next": "FINISH"}}
Only output the JSON, nothing else."""


def supervisor(state: SupervisorState) -> dict:
    outputs_summary = "\n".join(
        f"[{k}]: {v[:300]}..." if len(v) > 300 else f"[{k}]: {v}"
        for k, v in state.get("worker_outputs", {}).items()
    )

    messages = [
        SystemMessage(content=SUPERVISOR_SYSTEM),
        *state["messages"],
    ]
    if outputs_summary:
        messages.append(HumanMessage(content=f"Worker outputs so far:\n{outputs_summary}"))

    response = llm.invoke(messages)

    try:
        data = json.loads(response.content.strip())
        next_worker = data.get("next", "FINISH")
    except Exception:
        # Fallback: try to extract from text
        content = response.content.lower()
        next_worker = "FINISH"
        for w in WORKERS:
            if w in content:
                next_worker = w
                break

    # Safety: cap at 6 iterations
    iteration = state.get("iteration", 0) + 1
    if iteration >= 6:
        next_worker = "FINISH"

    return {
        "next_worker": next_worker,
        "iteration": iteration,
        "messages": [response]
    }


def route_to_worker(state: SupervisorState) -> str:
    nw = state["next_worker"]
    return END if nw == "FINISH" else nw


# ── Workers ───────────────────────────────────────────────────────────────
def _get_original_task(messages):
    for m in messages:
        if isinstance(m, HumanMessage):
            return m.content
    return "unknown task"


def researcher(state: SupervisorState) -> dict:
    task = _get_original_task(state["messages"])
    response = llm.invoke([
        SystemMessage(content="You are a researcher. Gather key facts, context, and data points for the task."),
        HumanMessage(content=f"Research task: {task}")
    ])
    outputs = dict(state.get("worker_outputs", {}))
    outputs["researcher"] = response.content
    return {
        "worker_outputs": outputs,
        "messages": [HumanMessage(content=f"[researcher]: {response.content}")]
    }


def writer(state: SupervisorState) -> dict:
    task = _get_original_task(state["messages"])
    research = state.get("worker_outputs", {}).get("researcher", "No research yet.")
    response = llm.invoke([
        SystemMessage(content="You are a writer. Use the research to write a clear, well-structured response."),
        HumanMessage(content=f"Task: {task}\n\nResearch:\n{research}")
    ])
    outputs = dict(state.get("worker_outputs", {}))
    outputs["writer"] = response.content
    return {
        "worker_outputs": outputs,
        "messages": [HumanMessage(content=f"[writer]: {response.content}")]
    }


def critic(state: SupervisorState) -> dict:
    draft = state.get("worker_outputs", {}).get("writer", "No draft yet.")
    response = llm.invoke([
        SystemMessage(content=(
            "You are a critic. Review the draft for accuracy, clarity, and completeness. "
            "Provide specific improvements or confirm it's ready."
        )),
        HumanMessage(content=f"Draft to review:\n{draft}")
    ])
    outputs = dict(state.get("worker_outputs", {}))
    outputs["critic"] = response.content
    return {
        "worker_outputs": outputs,
        "messages": [HumanMessage(content=f"[critic]: {response.content}")]
    }


# ── Graph ─────────────────────────────────────────────────────────────────
def build_supervisor_graph():
    builder = StateGraph(SupervisorState)

    builder.add_node("supervisor", supervisor)
    builder.add_node("researcher", researcher)
    builder.add_node("writer", writer)
    builder.add_node("critic", critic)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route_to_worker)

    # All workers report back to supervisor
    for worker in WORKERS:
        builder.add_edge(worker, "supervisor")

    return builder.compile()


graph = build_supervisor_graph()
