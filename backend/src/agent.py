from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from config import Configuration
from models import ResearchState, SummaryStateOutput, TodoItem
from services.notes import NoteManager
from services.planner import PlanningService
from services.reporter import ReportingService
from services.search import dispatch_search, prepare_research_context
from services.summarizer import SummarizationService

logger = logging.getLogger(__name__)

_CONFIG_KEY = "research_config"


def _get_config(runnable_config: RunnableConfig) -> Configuration:
    cfg = runnable_config.get("configurable", {}).get(_CONFIG_KEY)
    if cfg is None:
        return Configuration.from_env()
    return cfg


def plan_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
    cfg = _get_config(config)
    llm = cfg.create_llm(temperature=0.0)
    planner = PlanningService(llm, cfg)

    temp_state = _make_legacy_state(state)
    todo_items = planner.plan_todo_list(temp_state)

    if not todo_items:
        todo_items = [planner.create_fallback_task(temp_state)]

    for task in todo_items:
        task.stream_token = f"task_{task.id}"

    events: list[dict[str, Any]] = [
        {"type": "status", "message": "初始化研究流程"},
        {
            "type": "todo_list",
            "tasks": [_serialize_task(t) for t in todo_items],
            "step": 0,
        },
    ]

    return {
        "todo_items": todo_items,
        "stream_events": events,
    }


def route_tasks(state: ResearchState) -> list[Send]:
    sends: list[Send] = []
    for task in state.todo_items:
        if task.status in ("completed", "skipped"):
            continue
        sends.append(Send("execute_task", {"task_id": task.id}))
    return sends


def execute_task_node(
    state: ResearchState,
    config: RunnableConfig,
    task_id: int,
) -> dict[str, Any]:
    cfg = _get_config(config)
    task = _find_task(state, task_id)
    if task is None:
        return {"stream_events": []}

    task.status = "in_progress"

    events: list[dict[str, Any]] = []
    step = task.id

    events.append({
        "type": "task_status",
        "task_id": task.id,
        "status": "in_progress",
        "title": task.title,
        "intent": task.intent,
        "note_id": task.note_id,
        "note_path": task.note_path,
        "step": step,
    })

    search_result, notices, answer_text, backend = dispatch_search(
        task.query,
        cfg,
        state.research_loop_count,
    )
    task.notices = notices
    task.backend = backend

    for notice in notices:
        if notice:
            events.append({
                "type": "status",
                "message": notice,
                "task_id": task.id,
                "step": step,
            })

    if not search_result or not search_result.get("results"):
        task.status = "skipped"
        events.append({
            "type": "task_status",
            "task_id": task.id,
            "status": "skipped",
            "title": task.title,
            "intent": task.intent,
            "note_id": task.note_id,
            "note_path": task.note_path,
            "step": step,
        })
        return {"stream_events": events}

    sources_summary, context = prepare_research_context(
        search_result, answer_text, cfg,
    )
    task.sources_summary = sources_summary
    task.search_result = search_result
    task.context = context

    events.append({
        "type": "sources",
        "task_id": task.id,
        "latest_sources": sources_summary,
        "raw_context": context,
        "step": step,
        "backend": backend,
        "note_id": task.note_id,
        "note_path": task.note_path,
    })

    llm = cfg.create_llm(temperature=0.0)
    summarizer = SummarizationService(llm, cfg)
    temp_state = _make_legacy_state(state)
    summary_text = summarizer.summarize_task(temp_state, task, context)

    task.summary = summary_text.strip() if summary_text else "暂无可用信息"
    task.status = "completed"

    events.append({
        "type": "task_status",
        "task_id": task.id,
        "status": "completed",
        "summary": task.summary,
        "sources_summary": task.sources_summary,
        "note_id": task.note_id,
        "note_path": task.note_path,
        "step": step,
    })

    return {
        "web_research_results": [context],
        "sources_gathered": [sources_summary],
        "research_loop_count": state.research_loop_count + 1,
        "stream_events": events,
    }


def report_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
    cfg = _get_config(config)
    llm = cfg.create_llm(temperature=0.0)
    reporting = ReportingService(llm, cfg)

    temp_state = _make_legacy_state(state)
    report = reporting.generate_report(temp_state)

    events: list[dict[str, Any]] = []

    note_event = _persist_final_report(state, cfg, report)
    if note_event:
        events.append(note_event)

    events.append({
        "type": "final_report",
        "report": report,
        "note_id": temp_state.report_note_id,
        "note_path": temp_state.report_note_path,
    })
    events.append({"type": "done"})

    return {
        "structured_report": report,
        "running_summary": report,
        "stream_events": events,
    }


def build_graph() -> StateGraph:
    graph = StateGraph(ResearchState)

    graph.add_node("plan", plan_node)
    graph.add_node("execute_task", execute_task_node)
    graph.add_node("report", report_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_tasks, ["execute_task"])
    graph.add_edge("execute_task", "report")
    graph.add_edge("report", END)

    return graph


class DeepResearchAgent:
    def __init__(self, config: Configuration | None = None) -> None:
        self.config = config or Configuration.from_env()
        self._graph = build_graph().compile()

    def _runnable_config(self) -> RunnableConfig:
        return {"configurable": {_CONFIG_KEY: self.config}}

    def run(self, topic: str) -> SummaryStateOutput:
        result = self._graph.invoke(
            {"research_topic": topic},
            config=self._runnable_config(),
        )
        return _to_output(result)

    def run_stream(self, topic: str) -> Iterator[dict[str, Any]]:
        for event in self._graph.stream(
            {"research_topic": topic},
            config=self._runnable_config(),
        ):
            for node_name, node_state in event.items():
                stream_events = node_state.get("stream_events", [])
                for evt in stream_events:
                    yield evt

    @property
    def graph(self):
        return self._graph


def _find_task(state: ResearchState, task_id: int) -> TodoItem | None:
    for task in state.todo_items:
        if task.id == task_id:
            return task
    return None


def _serialize_task(task: TodoItem) -> dict[str, Any]:
    return {
        "id": task.id,
        "title": task.title,
        "intent": task.intent,
        "query": task.query,
        "status": task.status,
        "summary": task.summary,
        "sources_summary": task.sources_summary,
        "note_id": task.note_id,
        "note_path": task.note_path,
        "stream_token": task.stream_token,
    }


def _make_legacy_state(state: ResearchState):
    from models import SummaryState
    return SummaryState(
        research_topic=state.research_topic,
        web_research_results=list(state.web_research_results),
        sources_gathered=list(state.sources_gathered),
        research_loop_count=state.research_loop_count,
        running_summary=state.running_summary,
        todo_items=list(state.todo_items),
        structured_report=state.structured_report,
        report_note_id=state.report_note_id,
        report_note_path=state.report_note_path,
    )


def _persist_final_report(
    state: ResearchState,
    config: Configuration,
    report: str,
) -> dict[str, Any] | None:
    if not config.enable_notes or not report or not report.strip():
        return None

    note_manager = NoteManager(config.notes_workspace)
    note_title = f"研究报告：{state.research_topic}".strip() or "研究报告"
    tags = ["deep_research", "report"]
    content = report.strip()

    note_id = None
    for task in state.todo_items:
        if task.note_id:
            result = note_manager.update_note(
                note_id=task.note_id,
                title=note_title,
                note_type="conclusion",
                tags=tags,
                content=content,
            )
            if result.get("status") != "error":
                note_id = task.note_id
                break

    if not note_id:
        result = note_manager.create_note(
            title=note_title,
            note_type="conclusion",
            tags=tags,
            content=content,
        )
        note_id = result.get("note_id")

    if not note_id:
        return None

    note_path = None
    if config.notes_workspace:
        note_path = str(Path(config.notes_workspace) / f"{note_id}.md")

    payload: dict[str, Any] = {
        "type": "report_note",
        "note_id": note_id,
        "title": note_title,
        "content": content,
    }
    if note_path:
        payload["note_path"] = note_path

    return payload


def _to_output(result: dict[str, Any]) -> SummaryStateOutput:
    todo_items = result.get("todo_items", [])
    report = result.get("structured_report") or result.get("running_summary") or ""
    return SummaryStateOutput(
        running_summary=report,
        report_markdown=report,
        todo_items=todo_items,
    )


def run_deep_research(topic: str, config: Configuration | None = None) -> SummaryStateOutput:
    agent = DeepResearchAgent(config=config)
    return agent.run(topic)
