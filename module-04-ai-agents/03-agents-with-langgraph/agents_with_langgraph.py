"""Run the same retrieval agent by hand, with create_agent, and as a StateGraph."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable

MODULE_4 = Path(__file__).resolve().parents[1]
if str(MODULE_4) not in sys.path:
    sys.path.insert(0, str(MODULE_4))

import bootstrap  # noqa: F401
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from rag.adapters.chroma_store import ChromaStore
from rag.data import Chunk, Question, load_corpus, load_questions
from rag.pipeline import index, retrieve
from spike import K_TOOL, MAX_STEPS, OLLAMA_URL, SYSTEM_PROMPT, Run, answer_metrics, run_agent

MODEL = os.getenv("MODEL", "llama3.1:8b").removeprefix("ollama_chat/")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0"))


def add_unique(existing: list[Chunk], incoming: list[Chunk]) -> None:
    seen = {chunk.id for chunk in existing}
    existing.extend(chunk for chunk in incoming if chunk.id not in seen)


def search_tool(store: ChromaStore, sources: list[Chunk], counters: dict[str, int]):
    @tool("search_course")
    def search_course(query: str) -> str:
        """Search course lessons using a focused semantic query."""
        counters["valid"] += 1
        chunks = [chunk for chunk, _ in retrieve(store, query, K_TOOL)]
        add_unique(sources, chunks)
        numbers = {chunk.id: number for number, chunk in enumerate(sources, start=1)}
        return "\n\n".join(
            f"[{numbers[chunk.id]}] ({chunk.lesson_title} > {chunk.heading})\n{chunk.text}" for chunk in chunks
        )

    return search_course


def to_run(question: Question, messages, sources: list[Chunk], seconds: float, counters: dict[str, int]) -> Run:
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    attempted = sum(len(message.tool_calls) for message in ai_messages)
    answer = str(ai_messages[-1].content).strip() if ai_messages else ""
    return Run(
        question=question.question,
        answerable=question.answerable,
        answer=answer,
        retrieved_ids=[chunk.id for chunk in sources],
        searches=counters["valid"],
        attempted_calls=attempted,
        valid_calls=counters["valid"],
        model_calls=len(ai_messages),
        seconds=seconds,
    )


def run_create_agent(store: ChromaStore, question: Question) -> Run:
    sources: list[Chunk] = []
    counters = {"valid": 0}
    search = search_tool(store, sources, counters)
    model = ChatOllama(model=MODEL, base_url=OLLAMA_URL, temperature=0)
    agent = create_agent(model=model, tools=[search], system_prompt=SYSTEM_PROMPT)
    started = time.perf_counter()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question.question}]},
        config={"recursion_limit": MAX_STEPS * 2 + 1},
    )
    return to_run(question, result["messages"], sources, time.perf_counter() - started, counters)


def run_state_graph(store: ChromaStore, question: Question) -> Run:
    sources: list[Chunk] = []
    counters = {"valid": 0}
    search = search_tool(store, sources, counters)
    model = ChatOllama(model=MODEL, base_url=OLLAMA_URL, temperature=0).bind_tools([search])

    def call_model(state: MessagesState):
        response = model.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode([search]))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition, {"tools": "tools", "__end__": END})
    builder.add_edge("tools", "model")
    graph = builder.compile()

    started = time.perf_counter()
    result = graph.invoke(
        {"messages": [HumanMessage(content=question.question)]},
        config={"recursion_limit": MAX_STEPS * 2 + 1},
    )
    return to_run(question, result["messages"], sources, time.perf_counter() - started, counters)


def run_version(name: str, runner: Callable[[ChromaStore, Question], Run], store, questions):
    runs = []
    for number, question in enumerate(questions, start=1):
        run = runner(store, question)
        runs.append(run)
        print(f"{name} {number:>2}/{len(questions)} searches={run.searches} calls={run.model_calls} seconds={run.seconds:.1f}", flush=True)
    metrics = answer_metrics(runs, questions)
    print(f"\n{name}: recall@5 {metrics['recall_at_5']:.2f}, hit@5 {metrics['hit_at_5']}, "
          f"searches/question {metrics['searches_per_question']:.2f}, faithfulness {metrics['faithfulness']}, "
          f"refusal {metrics['refusal']}, calls/question {metrics['model_calls_per_question']:.2f}, "
          f"seconds/question {metrics['seconds_per_question']:.2f}\n")
    return metrics


def main() -> int:
    questions = load_questions()
    if MAX_QUESTIONS:
        questions = questions[:MAX_QUESTIONS]
    store = ChromaStore(collection="module_04_langgraph")
    index(store, load_corpus())
    try:
        run_version("hand-written", lambda s, q: run_agent(s, q, MODEL), store, questions)
        run_version("create_agent", run_create_agent, store, questions)
        run_version("StateGraph", run_state_graph, store, questions)
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
