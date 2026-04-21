"""
graphs/cyclic_agent.py
─────────────────────────────────────────────────────────────────────────────
Topology 2: Cyclic Agent Loop (ReAct pattern)

  [START] → agent ──(has tool calls)──→ tools → agent → ...
                 └──(no tool calls)──→ [END]

The LLM decides when to call tools and when to stop.
─────────────────────────────────────────────────────────────────────────────
"""

from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from tools.search_tools import ALL_TOOLS
from utils.llm import get_llm

llm = get_llm()
llm_with_tools = llm.bind_tools(ALL_TOOLS)


# ── State ─────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    memory_context: str   # injected from MemoryStore before invocation


# ── Nodes ─────────────────────────────────────────────────────────────────
BASE_SYSTEM = """You are a helpful assistant with access to tools:
- calculator: evaluate math expressions
- word_counter: count words/characters in text
- text_transformer: transform text (upper/lower/title/reverse)
- summarizer_tool: preview long texts

Use tools when helpful. When you have the answer, respond directly."""


def agent(state: AgentState) -> dict:
    mem = state.get("memory_context", "")
    system = BASE_SYSTEM + (f"\n\n{mem}" if mem else "")
    messages = [SystemMessage(content=system)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# ── Graph ─────────────────────────────────────────────────────────────────
def build_cyclic_graph():
    builder = StateGraph(AgentState)

    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(ALL_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile()


graph = build_cyclic_graph()
