"""
run.py
─────────────────────────────────────────────────────────────────────────────
CLI runner — test any topology from the terminal.

Usage:
  python run.py                          # interactive menu
  python run.py --topology sequential    # run specific topology
  python run.py --topology all           # run all topologies with a demo prompt
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import json
import os
import sys
from dotenv import load_dotenv

load_dotenv()

# ── Pretty printer ────────────────────────────────────────────────────────
def print_header(title: str):
    width = 70
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def print_state(state: dict):
    """Print final state in a readable format."""
    print("\n📦 Final State:")
    for key, val in state.items():
        if key == "messages":
            print(f"\n  messages ({len(val)} total):")
            for i, m in enumerate(val[-3:]):  # show last 3
                role = getattr(m, "type", "?")
                content = str(m.content)[:300]
                print(f"    [{i}] {role}: {content}{'...' if len(str(m.content)) > 300 else ''}")
        elif isinstance(val, dict):
            print(f"\n  {key}:")
            for k, v in val.items():
                preview = str(v)[:200]
                print(f"    {k}: {preview}{'...' if len(str(v)) > 200 else ''}")
        else:
            preview = str(val)[:300]
            print(f"\n  {key}: {preview}{'...' if len(str(val)) > 300 else ''}")


# ── Topology runners ──────────────────────────────────────────────────────
def run_sequential(prompt: str):
    print_header("Topology 1: Sequential Chain  →  planner → executor → reviewer")
    from graphs.sequential import graph
    result = graph.invoke({"user_input": prompt})
    print_state(result)
    print(f"\n✅ Final Answer:\n{result.get('final_answer', '')}")


def run_cyclic(prompt: str):
    print_header("Topology 2: Cyclic Agent Loop  (ReAct — LLM + Tools)")
    from langchain_core.messages import HumanMessage
    from graphs.cyclic_agent import graph
    result = graph.invoke({"messages": [HumanMessage(content=prompt)]})
    print_state(result)
    last = result["messages"][-1]
    print(f"\n✅ Final Answer:\n{last.content}")


def run_branching(prompt: str):
    print_header("Topology 3: Branching / Router  →  router → specialist → formatter")
    from graphs.branching import graph
    result = graph.invoke({"user_input": prompt})
    print(f"\n  🔀 Route taken: {result.get('route', '?').upper()}")
    print_state(result)
    print(f"\n✅ Final Answer:\n{result.get('final_answer', '')}")


def run_supervisor(prompt: str):
    print_header("Topology 4: Supervisor  (man-in-the-middle)")
    from langchain_core.messages import HumanMessage
    from graphs.supervisor import graph
    result = graph.invoke({
        "messages": [HumanMessage(content=prompt)],
        "worker_outputs": {},
        "iteration": 0,
        "next_worker": "",
    })
    print_state(result)
    outputs = result.get("worker_outputs", {})
    if "writer" in outputs:
        print(f"\n✅ Final Content (writer):\n{outputs['writer'][:600]}")
    elif "critic" in outputs:
        print(f"\n✅ Critic review:\n{outputs['critic'][:600]}")


def run_multi_agent(prompt: str):
    print_header("Topology 5: Multi-Agent Network  (peer-to-peer handoffs)")
    from langchain_core.messages import HumanMessage
    from graphs.multi_agent import graph
    result = graph.invoke({
        "messages": [HumanMessage(content=prompt)],
        "next_agent": "analyst",
        "hop_count": 0,
        "final_output": "",
    })
    print_state(result)
    print(f"\n✅ Final Output:\n{result.get('final_output', '')[:600]}")


def run_hierarchical(prompt: str):
    print_header("Topology 6: Hierarchical Teams  (top supervisor → sub-teams)")
    from langchain_core.messages import HumanMessage
    from graphs.hierarchical import graph
    result = graph.invoke({
        "messages": [HumanMessage(content=prompt)],
        "top_next": "",
        "research_next": "",
        "content_next": "",
        "research_outputs": {},
        "content_outputs": {},
        "iteration": 0,
    })
    print_state(result)
    content_outputs = result.get("content_outputs", {})
    final = content_outputs.get("editor") or content_outputs.get("writer", "")
    if final:
        print(f"\n✅ Final Content (editor):\n{final[:600]}")


# ── Demo prompts per topology ─────────────────────────────────────────────
DEMO_PROMPTS = {
    "sequential":   "Explain the key differences between SQL and NoSQL databases.",
    "cyclic":       "What is 1234 * 5678? Also count the words in: 'The quick brown fox jumps over the lazy dog'.",
    "branching":    "Solve: (144 / 12) + (7 * 8) - 15",
    "supervisor":   "Write a short blog post about the benefits of remote work.",
    "multi_agent":  "Climate change is primarily caused by volcanic eruptions, not human activity.",
    "hierarchical": "What are the main use cases and trade-offs of microservices architecture?",
}

TOPOLOGIES = {
    "sequential":   run_sequential,
    "cyclic":       run_cyclic,
    "branching":    run_branching,
    "supervisor":   run_supervisor,
    "multi_agent":  run_multi_agent,
    "hierarchical": run_hierarchical,
}


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="LangGraph Topology Runner")
    parser.add_argument("--topology", choices=[*TOPOLOGIES.keys(), "all"], default=None)
    parser.add_argument("--prompt", default=None, help="Custom prompt to use")
    args = parser.parse_args()

    if args.topology is None:
        # Interactive menu
        print("\n🧪 LangGraph Topology Tester")
        print("─" * 40)
        for i, name in enumerate(TOPOLOGIES.keys(), 1):
            print(f"  {i}. {name}")
        print("  7. Run ALL with demo prompts")
        print("─" * 40)

        choice = input("Choose topology (1-7): ").strip()
        try:
            idx = int(choice) - 1
            if idx == 6:
                args.topology = "all"
            else:
                args.topology = list(TOPOLOGIES.keys())[idx]
        except (ValueError, IndexError):
            print("Invalid choice.")
            sys.exit(1)

    if args.topology == "all":
        for name, runner in TOPOLOGIES.items():
            prompt = args.prompt or DEMO_PROMPTS[name]
            print(f"\n🔹 Prompt: {prompt}")
            try:
                runner(prompt)
            except Exception as e:
                print(f"❌ Error in {name}: {e}")
    else:
        prompt = args.prompt or DEMO_PROMPTS[args.topology]
        if args.prompt is None:
            custom = input(f"\n💬 Enter prompt (or press Enter for demo): ").strip()
            if custom:
                prompt = custom
        print(f"\n🔹 Prompt: {prompt}")
        TOPOLOGIES[args.topology](prompt)


if __name__ == "__main__":
    main()
