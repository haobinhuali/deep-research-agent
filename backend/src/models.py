from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, List

from langgraph.graph import MessagesState


@dataclass(kw_only=True)
class TodoItem:
    id: int
    title: str
    intent: str
    query: str
    status: str = field(default="pending")
    summary: str | None = field(default=None)
    sources_summary: str | None = field(default=None)
    notices: list[str] = field(default_factory=list)
    note_id: str | None = field(default=None)
    note_path: str | None = field(default=None)
    stream_token: str | None = field(default=None)
    search_result: dict[str, Any] | None = field(default=None)
    context: str | None = field(default=None)
    backend: str | None = field(default=None)


@dataclass(kw_only=True)
class SummaryState:
    research_topic: str | None = field(default=None)
    search_query: str | None = field(default=None)
    web_research_results: list[str] = field(default_factory=list)
    sources_gathered: list[str] = field(default_factory=list)
    research_loop_count: int = field(default=0)
    running_summary: str | None = field(default=None)
    todo_items: list[TodoItem] = field(default_factory=list)
    structured_report: str | None = field(default=None)
    report_note_id: str | None = field(default=None)
    report_note_path: str | None = field(default=None)


class ResearchState(MessagesState):
    research_topic: str = ""
    web_research_results: Annotated[list[str], operator.add] = field(default_factory=list)
    sources_gathered: Annotated[list[str], operator.add] = field(default_factory=list)
    research_loop_count: int = 0
    running_summary: str = ""
    todo_items: list[TodoItem] = field(default_factory=list)
    structured_report: str | None = None
    report_note_id: str | None = None
    report_note_path: str | None = None
    stream_events: Annotated[list[dict[str, Any]], operator.add] = field(default_factory=list)


@dataclass(kw_only=True)
class SummaryStateOutput:
    running_summary: str = field(default=None)
    report_markdown: str | None = field(default=None)
    todo_items: List[TodoItem] = field(default_factory=list)
