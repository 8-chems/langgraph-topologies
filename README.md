# LangGraph Topology Explorer

Six LangGraph agent topologies with **Groq LLMs**, **persistent memory**, a **Streamlit UI**, and full **LangGraph Studio** support — all in Docker.

---

## 📁 Project Structure

```
langgraph-topologies/
├── app.py                     ← Streamlit UI (main entrypoint)
├── graphs/
│   ├── sequential.py          # Topology 1 – Sequential Chain
│   ├── cyclic_agent.py        # Topology 2 – Cyclic Agent Loop (ReAct)
│   ├── branching.py           # Topology 3 – Branching / Router
│   ├── supervisor.py          # Topology 4 – Supervisor (man-in-the-middle)
│   ├── multi_agent.py         # Topology 5 – Multi-Agent Network (P2P)
│   └── hierarchical.py        # Topology 6 – Hierarchical Teams
├── memory/
│   ├── store.py               # 3-tier memory system (session/SQLite/facts)
│   └── extractor.py           # LLM-powered fact extraction after each turn
├── tools/
│   └── search_tools.py        # calculator, word_counter, text_transformer, search
├── utils/
│   └── llm.py                 # Groq LLM factory
├── run.py                     # CLI runner (no UI needed)
├── langgraph.json             # LangGraph Studio config (all 6 graphs)
├── docker-compose.yml         # streamlit + langgraph-api + cli
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Configure

```bash
cp .env.example .env
# Fill in:
#   GROQ_API_KEY      → https://console.groq.com
#   LANGSMITH_API_KEY → https://smith.langchain.com (free, for Studio)
#   TAVILY_API_KEY    → optional, enables web search tool
```

### 2. Run everything (Streamlit + LangGraph Studio server)

```bash
docker compose up
```

- **Streamlit UI** → http://localhost:8501
- **LangGraph Studio** → open the desktop app, connect to http://localhost:8123

### 3. Run locally (no Docker)

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🖥️ Streamlit UI Features

| Feature | Description |
|---------|-------------|
| **Topology switcher** | Switch between all 6 graph patterns from the sidebar |
| **Chat interface** | Full chat UI with streaming spinner and per-message metadata |
| **Execution details** | Each response shows nodes visited, route taken, iterations, tool calls |
| **Memory panel** | Live fact counter, extracted facts viewer with delete/add |
| **History tab** | Full searchable conversation history, filterable by topology |
| **Multi-user** | Switch user IDs — each gets their own isolated SQLite memory |
| **Export** | Download full memory as JSON |
| **Demo prompts** | One-click demo prompts tuned for each topology |
| **About tab** | Topology reference + memory architecture docs |

---

## 🧠 Memory Architecture

Three memory tiers work together:

```
┌─────────────────────────────────────────────────────────┐
│  Short-term  │  Python list  │  Current session only    │
├─────────────────────────────────────────────────────────┤
│  Long-term   │  SQLite turns │  Per user × topology     │
├─────────────────────────────────────────────────────────┤
│  Semantic    │  SQLite facts │  Per user (all topologies)│
└─────────────────────────────────────────────────────────┘
```

**Automatic fact extraction** runs after every turn using `llama-3.1-8b-instant` in a background thread. Extracted facts (e.g. "user prefers Python", "user company is Acme") are injected into agent system prompts on future turns — giving every graph cross-session context.

---

## 🗺️ Topology Reference

| # | Name | Flow | Best for |
|---|------|------|---------|
| 1 | Sequential Chain | planner→executor→reviewer | Predictable pipelines |
| 2 | Cyclic Agent (ReAct) | agent↔tools loop | Dynamic tool use |
| 3 | Branching Router | router→specialist→merge | Multi-type inputs |
| 4 | Supervisor | supervisor↔[workers] | Content creation |
| 5 | Multi-Agent P2P | agent handoffs | Fact-checking, analysis |
| 6 | Hierarchical Teams | top→sub-supervisors→workers | Complex multi-phase tasks |

---

## 🔧 Customization

**Change model** in `utils/llm.py`:
```python
def get_llm(model: str = "llama-3.3-70b-versatile", ...):
```
Other Groq models: `llama-3.1-8b-instant`, `mixtral-8x7b-32768`, `gemma2-9b-it`

**Add a topology:**
1. Create `graphs/my_topology.py` with `graph = ...` at module level
2. Add to `langgraph.json` and `TOPOLOGIES` dict in `app.py`

**Add a tool:** Add `@tool` function to `tools/search_tools.py` → append to `ALL_TOOLS`
