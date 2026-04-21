"""
app.py  –  LangGraph Topology Explorer  (Streamlit UI)
─────────────────────────────────────────────────────────────────────────────
Full-featured UI with:
  • Topology selector (6 graph patterns)
  • Persistent multi-user memory (SQLite)
  • Real-time streaming node execution indicator
  • Chat history with metadata expansion
  • Semantic fact memory panel
  • Export / clear conversation controls
─────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import time
import json
import threading
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

# ── Bootstrap path so imports work when run from project root ─────────────
sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

# ── Page config (must be first Streamlit call) ────────────────────────────
st.set_page_config(
    page_title="LangGraph Topology Explorer",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy imports after env is loaded ─────────────────────────────────────
from memory.store import MemoryStore
from memory.extractor import extract_and_save_facts
from langchain_core.messages import HumanMessage

# ── Topology metadata ─────────────────────────────────────────────────────
TOPOLOGIES = {
    "sequential": {
        "label": "1 · Sequential Chain",
        "icon": "➡️",
        "description": "Fixed pipeline: Planner → Executor → Reviewer",
        "flow": "START → planner → executor → reviewer → END",
        "color": "#7F77DD",
        "demo": "Explain the key differences between SQL and NoSQL databases.",
    },
    "cyclic_agent": {
        "label": "2 · Cyclic Agent (ReAct)",
        "icon": "🔄",
        "description": "LLM loops with tool calls until task is complete",
        "flow": "START → agent ↔ tools → END",
        "color": "#1D9E75",
        "demo": "What is 1234 * 5678? Then count the words in 'The quick brown fox jumps over the lazy dog'.",
    },
    "branching": {
        "label": "3 · Branching Router",
        "icon": "🔀",
        "description": "Router classifies input → specialist → merge",
        "flow": "START → router → [math|text|general] → formatter → END",
        "color": "#D85A30",
        "demo": "Solve: (144 / 12) + (7 * 8) - 15",
    },
    "supervisor": {
        "label": "4 · Supervisor",
        "icon": "👔",
        "description": "Central LLM orchestrates researcher, writer, critic",
        "flow": "START → supervisor ↔ [researcher|writer|critic] → END",
        "color": "#BA7517",
        "demo": "Write a short blog post about the benefits of remote work.",
    },
    "multi_agent": {
        "label": "5 · Multi-Agent (P2P)",
        "icon": "🕸️",
        "description": "Agents hand off to each other peer-to-peer",
        "flow": "START → analyst → summarizer ↔ fact_checker → END",
        "color": "#378ADD",
        "demo": "Climate change is primarily caused by volcanic eruptions, not human activity.",
    },
    "hierarchical": {
        "label": "6 · Hierarchical Teams",
        "icon": "🏢",
        "description": "Top supervisor delegates to sub-supervisors & teams",
        "flow": "START → top_sup → [research_sup|content_sup] → workers → END",
        "color": "#993556",
        "demo": "What are the main use cases and trade-offs of microservices architecture?",
    },
}

# ── Session state helpers ─────────────────────────────────────────────────
def init_session():
    defaults = {
        "user_id": "user_01",
        "topology": "sequential",
        "running": False,
        "node_log": [],          # list of (node_name, timestamp) for current run
        "chat_display": [],      # list of {role, content, meta, topology} for UI
        "last_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_store() -> MemoryStore:
    """One MemoryStore per user_id, cached in session state."""
    uid = st.session_state.user_id
    key = f"store_{uid}"
    if key not in st.session_state:
        st.session_state[key] = MemoryStore(user_id=uid)
    return st.session_state[key]


# ── Graph runners (each returns assistant_text, metadata) ─────────────────
def run_sequential(prompt: str, store: MemoryStore) -> tuple[str, dict]:
    from graphs.sequential import build_sequential_graph
    g = build_sequential_graph()
    result = g.invoke({
        "user_input": prompt,
        "memory_context": store.facts_as_context(),
        "plan": "", "execution": "", "review": "", "final_answer": "",
    })
    nodes = ["planner", "executor", "reviewer"]
    _log_nodes(nodes)
    return result.get("final_answer", ""), {
        "plan": result.get("plan", ""),
        "execution_preview": result.get("execution", "")[:300],
        "nodes_visited": nodes,
    }


def run_cyclic(prompt: str, store: MemoryStore) -> tuple[str, dict]:
    from graphs.cyclic_agent import build_cyclic_graph
    g = build_cyclic_graph()
    # Inject prior turns as messages
    prior = store.build_context_messages("cyclic_agent", last_n=4)
    prior_msgs = [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else type("AI", (), {"content": m["content"], "type": "ai"})()
        for m in prior
    ]
    result = g.invoke({
        "messages": [HumanMessage(content=prompt)],
        "memory_context": store.facts_as_context(),
    })
    msgs = result.get("messages", [])
    # Count tool calls
    tool_calls = sum(1 for m in msgs if hasattr(m, "tool_calls") and m.tool_calls)
    last_ai = next((m for m in reversed(msgs) if hasattr(m, "type") and m.type == "ai"), None)
    answer = last_ai.content if last_ai else ""
    _log_nodes(["agent"] + ["tools", "agent"] * tool_calls)
    return answer, {"tool_call_count": tool_calls, "total_messages": len(msgs), "nodes_visited": ["agent", "tools"]}


def run_branching(prompt: str, store: MemoryStore) -> tuple[str, dict]:
    from graphs.branching import build_branching_graph
    g = build_branching_graph()
    result = g.invoke({"user_input": prompt, "route": "", "branch_output": "", "final_answer": ""})
    route = result.get("route", "?")
    nodes = ["router", f"{route}_branch", "formatter"]
    _log_nodes(nodes)
    return result.get("final_answer", ""), {"route_taken": route, "nodes_visited": nodes}


def run_supervisor(prompt: str, store: MemoryStore) -> tuple[str, dict]:
    from graphs.supervisor import build_supervisor_graph
    g = build_supervisor_graph()
    result = g.invoke({
        "messages": [HumanMessage(content=prompt)],
        "worker_outputs": {},
        "iteration": 0,
        "next_worker": "",
    })
    outputs = result.get("worker_outputs", {})
    final = outputs.get("critic") or outputs.get("writer") or outputs.get("researcher") or ""
    workers_used = list(outputs.keys())
    _log_nodes(["supervisor"] + workers_used)
    return final, {"workers_used": workers_used, "iterations": result.get("iteration", 0), "nodes_visited": workers_used}


def run_multi_agent(prompt: str, store: MemoryStore) -> tuple[str, dict]:
    from graphs.multi_agent import build_multi_agent_graph
    g = build_multi_agent_graph()
    result = g.invoke({
        "messages": [HumanMessage(content=prompt)],
        "next_agent": "analyst",
        "hop_count": 0,
        "final_output": "",
    })
    hops = result.get("hop_count", 0)
    final = result.get("final_output", "")
    _log_nodes(["analyst"] + ["→ handoff"] * max(0, hops - 1))
    return final, {"hops": hops, "nodes_visited": ["analyst", "summarizer", "fact_checker"]}


def run_hierarchical(prompt: str, store: MemoryStore) -> tuple[str, dict]:
    from graphs.hierarchical import build_hierarchical_graph
    g = build_hierarchical_graph()
    result = g.invoke({
        "messages": [HumanMessage(content=prompt)],
        "top_next": "", "research_next": "", "content_next": "",
        "research_outputs": {}, "content_outputs": {},
        "iteration": 0,
    })
    c = result.get("content_outputs", {})
    final = c.get("editor") or c.get("writer") or ""
    r_keys = list(result.get("research_outputs", {}).keys())
    c_keys = list(c.keys())
    _log_nodes(["top_supervisor", "research_supervisor"] + r_keys + ["content_supervisor"] + c_keys)
    return final, {
        "research_workers": r_keys,
        "content_workers": c_keys,
        "iterations": result.get("iteration", 0),
        "nodes_visited": r_keys + c_keys,
    }


RUNNERS = {
    "sequential":   run_sequential,
    "cyclic_agent": run_cyclic,
    "branching":    run_branching,
    "supervisor":   run_supervisor,
    "multi_agent":  run_multi_agent,
    "hierarchical": run_hierarchical,
}


def _log_nodes(nodes: list[str]):
    st.session_state.node_log = [(n, time.time()) for n in nodes]


# ── Main run orchestrator ─────────────────────────────────────────────────
def execute_topology(prompt: str):
    topology = st.session_state.topology
    store = get_store()
    st.session_state.running = True
    st.session_state.node_log = []
    st.session_state.last_error = None

    try:
        runner = RUNNERS[topology]
        answer, meta = runner(prompt, store)

        # Persist to memory
        store.add_turn(topology, prompt, answer, meta)

        # Background fact extraction
        t = threading.Thread(
            target=extract_and_save_facts,
            args=(store, topology, prompt, answer),
            daemon=True,
        )
        t.start()

        # Add to display log
        st.session_state.chat_display.append({
            "role": "user", "content": prompt,
            "topology": topology, "meta": {},
        })
        st.session_state.chat_display.append({
            "role": "assistant", "content": answer,
            "topology": topology, "meta": meta,
        })

    except Exception as e:
        st.session_state.last_error = str(e)
    finally:
        st.session_state.running = False


# ── UI helpers ────────────────────────────────────────────────────────────
def topology_badge(key: str) -> str:
    t = TOPOLOGIES[key]
    return f"{t['icon']} {t['label']}"


def render_message(msg: dict, idx: int):
    role = msg["role"]
    content = msg["content"]
    topology = msg.get("topology", "")
    meta = msg.get("meta", {})
    topo_info = TOPOLOGIES.get(topology, {})

    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
    else:
        with st.chat_message("assistant"):
            # Topology badge
            if topology:
                color = topo_info.get("color", "#888")
                label = topo_info.get("label", topology)
                icon = topo_info.get("icon", "")
                st.markdown(
                    f'<span style="background:{color}22;color:{color};border:1px solid {color}55;'
                    f'padding:2px 10px;border-radius:20px;font-size:12px;font-weight:600">'
                    f'{icon} {label}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown("")

            st.markdown(content)

            # Expandable metadata
            if meta:
                nodes = meta.get("nodes_visited") or meta.get("workers_used", [])
                extra_parts = []
                if "route_taken" in meta:
                    extra_parts.append(f"🔀 Route: **{meta['route_taken']}**")
                if "tool_call_count" in meta:
                    extra_parts.append(f"🔧 Tool calls: **{meta['tool_call_count']}**")
                if "iterations" in meta:
                    extra_parts.append(f"🔁 Iterations: **{meta['iterations']}**")
                if "hops" in meta:
                    extra_parts.append(f"↪️ Hops: **{meta['hops']}**")
                if "workers_used" in meta:
                    extra_parts.append(f"👷 Workers: {', '.join(meta['workers_used'])}")
                if "research_workers" in meta:
                    extra_parts.append(f"🔬 Researchers: {', '.join(meta['research_workers'])}")
                if "content_workers" in meta:
                    extra_parts.append(f"✍️ Writers: {', '.join(meta['content_workers'])}")

                if extra_parts or nodes:
                    with st.expander("📊 Execution details", expanded=False):
                        if extra_parts:
                            for part in extra_parts:
                                st.markdown(f"- {part}")
                        if nodes:
                            st.markdown("**Nodes visited:**")
                            cols = st.columns(min(len(nodes), 6))
                            for i, node in enumerate(nodes):
                                with cols[i % len(cols)]:
                                    st.markdown(
                                        f'<div style="background:#f0f0f0;border-radius:6px;'
                                        f'padding:4px 8px;font-size:12px;text-align:center;'
                                        f'color:#333;margin:2px">{node}</div>',
                                        unsafe_allow_html=True,
                                    )
                        if "plan" in meta:
                            st.markdown("**Plan generated:**")
                            st.text(meta["plan"][:400])


# ── Sidebar ───────────────────────────────────────────────────────────────
def render_sidebar():
    store = get_store()

    with st.sidebar:
        st.markdown("## 🕸️ LangGraph Explorer")
        st.markdown("---")

        # ── User ID ───────────────────────────────────────────────────────
        with st.expander("👤 User / Session", expanded=False):
            new_uid = st.text_input("User ID", value=st.session_state.user_id, key="uid_input")
            if st.button("Switch user", use_container_width=True):
                st.session_state.user_id = new_uid
                st.session_state.chat_display = []
                st.rerun()

        st.markdown("---")

        # ── Topology picker ───────────────────────────────────────────────
        st.markdown("### 📐 Topology")
        for key, info in TOPOLOGIES.items():
            selected = st.session_state.topology == key
            btn_style = "primary" if selected else "secondary"
            if st.button(
                f"{info['icon']}  {info['label']}",
                key=f"topo_{key}",
                type=btn_style,
                use_container_width=True,
            ):
                st.session_state.topology = key
                st.rerun()

        # Flow diagram for selected topology
        topo = TOPOLOGIES[st.session_state.topology]
        st.markdown("")
        st.markdown(
            f'<div style="background:{topo["color"]}18;border-left:3px solid {topo["color"]};'
            f'padding:8px 12px;border-radius:0 6px 6px 0;font-size:12px;color:#555;margin-top:4px">'
            f'<b>{topo["description"]}</b><br><code style="font-size:11px">{topo["flow"]}</code></div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # ── Memory panel ──────────────────────────────────────────────────
        st.markdown("### 🧠 Memory")

        total_turns = store.count_turns()
        cur_turns = store.count_turns(st.session_state.topology)
        facts = store.get_facts()

        col1, col2 = st.columns(2)
        col1.metric("Total turns", total_turns)
        col2.metric("This topology", cur_turns)

        # Facts
        with st.expander(f"💡 Extracted facts ({len(facts)})", expanded=len(facts) > 0):
            if facts:
                for fact in facts:
                    c1, c2 = st.columns([3, 1])
                    c1.markdown(f"**{fact.key}**  \n{fact.value}")
                    if c2.button("🗑", key=f"del_fact_{fact.key}", help="Delete fact"):
                        store.delete_fact(fact.key)
                        st.rerun()
                st.markdown("---")
                new_key = st.text_input("Add fact key", key="new_fact_key", placeholder="e.g. preferred_language")
                new_val = st.text_input("Add fact value", key="new_fact_val", placeholder="e.g. Python")
                if st.button("Add fact", use_container_width=True):
                    if new_key and new_val:
                        store.save_fact(new_key, new_val, "manual")
                        st.rerun()
            else:
                st.caption("No facts extracted yet. Facts are auto-detected from your conversations.")

        # Topologies used
        used = store.get_all_topologies_used()
        if used:
            with st.expander("📚 Topologies used", expanded=False):
                for t in used:
                    n = store.count_turns(t)
                    info = TOPOLOGIES.get(t, {})
                    icon = info.get("icon", "•")
                    st.markdown(f"{icon} **{t}** — {n} turn{'s' if n != 1 else ''}")

        st.markdown("---")

        # ── Controls ──────────────────────────────────────────────────────
        st.markdown("### ⚙️ Controls")

        if st.button("🗑 Clear current session chat", use_container_width=True):
            st.session_state.chat_display = []
            store.clear_session()
            st.rerun()

        if st.button("🗑 Clear topology history", use_container_width=True):
            store.clear_history(st.session_state.topology)
            st.session_state.chat_display = []
            st.rerun()

        col_a, col_b = st.columns(2)
        if col_a.button("💾 Export JSON", use_container_width=True):
            data = store.export_json()
            st.download_button(
                "⬇️ Download",
                data=data,
                file_name=f"memory_{store.user_id}.json",
                mime="application/json",
                use_container_width=True,
            )

        if col_b.button("🗑 Nuke all", use_container_width=True, type="primary"):
            store.clear_history()
            st.session_state.chat_display = []
            st.rerun()

        st.markdown("---")
        st.caption("Powered by Groq · LangGraph · LangSmith")


# ── History tab ───────────────────────────────────────────────────────────
def render_history_tab():
    store = get_store()
    st.markdown("### 📜 Full Conversation History")

    filter_topo = st.selectbox(
        "Filter by topology",
        ["all"] + list(TOPOLOGIES.keys()),
        format_func=lambda x: "All topologies" if x == "all" else TOPOLOGIES[x]["label"],
    )
    topo_filter = None if filter_topo == "all" else filter_topo
    turns = store.get_history(topology=topo_filter, last_n=50)

    if not turns:
        st.info("No history yet. Start a conversation in the Chat tab!")
        return

    for turn in reversed(turns):
        ts = datetime.fromtimestamp(turn.timestamp).strftime("%b %d %H:%M")
        topo_info = TOPOLOGIES.get(turn.topology, {})
        icon = topo_info.get("icon", "•")
        color = topo_info.get("color", "#888")

        with st.expander(
            f"{icon} [{ts}] {turn.topology} — {turn.user_msg[:60]}{'...' if len(turn.user_msg) > 60 else ''}",
            expanded=False,
        ):
            st.markdown(
                f'<span style="background:{color}22;color:{color};border:1px solid {color}55;'
                f'padding:2px 10px;border-radius:20px;font-size:11px">{turn.topology}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("**User:**")
            st.markdown(turn.user_msg)
            st.markdown("**Assistant:**")
            st.markdown(turn.assistant_msg[:800] + ("..." if len(turn.assistant_msg) > 800 else ""))
            if turn.metadata:
                st.json(turn.metadata, expanded=False)
            if st.button("🗑 Delete this turn", key=f"del_turn_{turn.id}"):
                store.delete_turn(turn.id)
                st.rerun()


# ── About tab ─────────────────────────────────────────────────────────────
def render_about_tab():
    st.markdown("## 📐 Topology Reference")
    for key, info in TOPOLOGIES.items():
        color = info["color"]
        with st.expander(f"{info['icon']} {info['label']}", expanded=False):
            st.markdown(
                f'<div style="background:{color}12;border-left:4px solid {color};'
                f'padding:12px 16px;border-radius:0 8px 8px 0">'
                f'<b>{info["description"]}</b><br><br>'
                f'<code>{info["flow"]}</code></div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Demo prompt:** *{info['demo']}*")
            if st.button(f"Try this demo →", key=f"demo_{key}"):
                st.session_state.topology = key
                st.session_state["_pending_prompt"] = info["demo"]
                st.rerun()

    st.markdown("---")
    st.markdown("## 🧠 Memory Architecture")
    st.markdown("""
| Tier | Storage | Scope | TTL |
|------|---------|-------|-----|
| **Short-term** | Python list | Current session | Until browser close |
| **Long-term** | SQLite `turns` table | Per user × topology | Permanent |
| **Semantic** | SQLite `facts` table | Per user (global) | Until deleted |

Facts are **auto-extracted** after each turn using a fast LLM (llama-3.1-8b-instant).
They are injected into graph prompts to give agents context across sessions.
    """)


# ── Main app ──────────────────────────────────────────────────────────────
def main():
    init_session()

    # ── Check API key ─────────────────────────────────────────────────────
    if not os.getenv("GROQ_API_KEY"):
        st.error("⚠️ GROQ_API_KEY not set. Please add it to your .env file.")
        st.stop()

    render_sidebar()

    # ── Header ────────────────────────────────────────────────────────────
    topo = TOPOLOGIES[st.session_state.topology]
    st.markdown(
        f'<h2 style="margin-bottom:0">{topo["icon"]} {topo["label"]}</h2>'
        f'<p style="color:#888;margin-top:2px">{topo["description"]}</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<code style="font-size:13px;background:#f5f5f5;padding:4px 10px;'
        f'border-radius:6px;color:#555">{topo["flow"]}</code>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab_chat, tab_history, tab_about = st.tabs(["💬 Chat", "📜 History", "ℹ️ About"])

    # ═══════════════════════════════════════════════════════════════════════
    # CHAT TAB
    # ═══════════════════════════════════════════════════════════════════════
    with tab_chat:

        # Node execution progress bar (shown while running)
        progress_container = st.empty()
        if st.session_state.running:
            with progress_container.container():
                st.markdown("**⚡ Running…**")
                node_log = st.session_state.get("node_log", [])
                if node_log:
                    cols = st.columns(min(len(node_log), 8))
                    for i, (node, _) in enumerate(node_log):
                        with cols[i % 8]:
                            st.markdown(
                                f'<div style="background:#7F77DD22;border:1px solid #7F77DD66;'
                                f'border-radius:6px;padding:4px 8px;font-size:12px;text-align:center">'
                                f'✅ {node}</div>',
                                unsafe_allow_html=True,
                            )

        # Error banner
        if st.session_state.last_error:
            st.error(f"❌ Error: {st.session_state.last_error}")

        # Quick demo button
        demo_prompt = topo["demo"]
        col_demo, col_clear = st.columns([3, 1])
        with col_demo:
            st.caption(f"💡 Demo: *{demo_prompt[:80]}{'...' if len(demo_prompt) > 80 else ''}*")
        with col_clear:
            if st.button("Use demo ↗", use_container_width=True):
                st.session_state["_pending_prompt"] = demo_prompt

        st.markdown("---")

        # ── Chat messages ─────────────────────────────────────────────────
        chat_container = st.container()
        with chat_container:
            # Load from DB on first render
            if not st.session_state.chat_display:
                store = get_store()
                turns = store.get_history(topology=st.session_state.topology, last_n=10)
                for t in turns:
                    topo_meta = t.metadata or {}
                    st.session_state.chat_display.append({
                        "role": "user", "content": t.user_msg,
                        "topology": t.topology, "meta": {},
                    })
                    st.session_state.chat_display.append({
                        "role": "assistant", "content": t.assistant_msg,
                        "topology": t.topology, "meta": topo_meta,
                    })

            if not st.session_state.chat_display:
                st.markdown(
                    '<div style="text-align:center;padding:60px 20px;color:#aaa">'
                    '<div style="font-size:48px">🕸️</div>'
                    '<div style="font-size:16px;margin-top:8px">Send a message to start exploring graphs</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                for i, msg in enumerate(st.session_state.chat_display):
                    render_message(msg, i)

        # ── Input ─────────────────────────────────────────────────────────
        pending = st.session_state.pop("_pending_prompt", None)
        prompt = st.chat_input(
            f"Ask the {topo['label']} agent…",
            disabled=st.session_state.running,
        )
        if pending and not prompt:
            prompt = pending

        if prompt and not st.session_state.running:
            # Optimistically render user message
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant"):
                    with st.spinner(f"{topo['icon']} Running {topo['label']}…"):
                        execute_topology(prompt)
            st.rerun()

    # ═══════════════════════════════════════════════════════════════════════
    # HISTORY TAB
    # ═══════════════════════════════════════════════════════════════════════
    with tab_history:
        render_history_tab()

    # ═══════════════════════════════════════════════════════════════════════
    # ABOUT TAB
    # ═══════════════════════════════════════════════════════════════════════
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
