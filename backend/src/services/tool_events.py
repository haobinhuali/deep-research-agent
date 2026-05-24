from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from langchain_core.callbacks import BaseCallbackHandler

from models import SummaryState, TodoItem

logger = logging.getLogger(__name__)


@dataclass
class ToolCallEvent:
    id: int
    agent: str
    tool: str
    raw_parameters: str
    parsed_parameters: dict[str, Any]
    result: str
    task_id: int | None
    note_id: str | None


class ToolCallTracker:
    """Collects tool call events from LangChain callbacks and converts them to SSE payloads."""

    def __init__(self, notes_workspace: str | None) -> None:
        self._notes_workspace = notes_workspace
        self._events: list[ToolCallEvent] = []
        self._cursor = 0
        self._lock = Lock()
        self._event_sink: Callable[[dict[str, Any]], None] | None = None
        self._current_agent_name: str = "unknown"

    def set_agent_name(self, name: str) -> None:
        self._current_agent_name = name

    def record_tool_call(
        self,
        tool_name: str,
        raw_parameters: str,
        parsed_parameters: dict[str, Any],
        result: str,
    ) -> None:
        task_id = self._infer_task_id(parsed_parameters)
        note_id: str | None = None

        if tool_name in ("note_create", "note_read", "note_update"):
            note_id = parsed_parameters.get("note_id")
            if note_id is None:
                note_id = self._extract_note_id(result)

        event = ToolCallEvent(
            id=len(self._events) + 1,
            agent=self._current_agent_name,
            tool=tool_name,
            raw_parameters=raw_parameters,
            parsed_parameters=parsed_parameters,
            result=result,
            task_id=task_id,
            note_id=note_id,
        )

        with self._lock:
            self._events.append(event)

        logger.info(
            "Tool call recorded: agent=%s tool=%s task_id=%s note_id=%s",
            self._current_agent_name,
            tool_name,
            task_id,
            note_id,
        )

        sink = self._event_sink
        if sink:
            sink(self._build_payload(event, step=None))

    def drain(self, state: SummaryState, *, step: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if self._cursor >= len(self._events):
                return []
            new_events = self._events[self._cursor:]
            self._cursor = len(self._events)

        if state.todo_items:
            for event in new_events:
                task_id = event.task_id
                note_id = event.note_id
                if task_id is None or not note_id:
                    continue
                self._attach_note_to_task(state.todo_items, task_id, note_id)

        payloads: list[dict[str, Any]] = []
        for event in new_events:
            payload = self._build_payload(event, step=step)
            payloads.append(payload)

        return payloads

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            self._cursor = 0

    def as_dicts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": event.id,
                    "agent": event.agent,
                    "tool": event.tool,
                    "raw_parameters": event.raw_parameters,
                    "parsed_parameters": event.parsed_parameters,
                    "result": event.result,
                    "task_id": event.task_id,
                    "note_id": event.note_id,
                }
                for event in self._events
            ]

    def set_event_sink(self, sink: Callable[[dict[str, Any]], None] | None) -> None:
        self._event_sink = sink

    def create_callback_handler(self) -> ToolEventCallbackHandler:
        return ToolEventCallbackHandler(self)

    def _build_payload(self, event: ToolCallEvent, step: int | None) -> dict[str, Any]:
        payload = {
            "type": "tool_call",
            "event_id": event.id,
            "agent": event.agent,
            "tool": event.tool,
            "parameters": event.parsed_parameters,
            "result": event.result,
            "task_id": event.task_id,
            "note_id": event.note_id,
        }
        if event.note_id and self._notes_workspace:
            note_path = Path(self._notes_workspace) / f"{event.note_id}.md"
            payload["note_path"] = str(note_path)
        if step is not None:
            payload["step"] = step
        return payload

    def _attach_note_to_task(self, tasks: list[TodoItem], task_id: int, note_id: str) -> None:
        for task in tasks:
            if task.id != task_id:
                continue
            if task.note_id != note_id:
                task.note_id = note_id
                if self._notes_workspace:
                    task.note_path = str(Path(self._notes_workspace) / f"{note_id}.md")
            elif task.note_path is None and self._notes_workspace:
                task.note_path = str(Path(self._notes_workspace) / f"{note_id}.md")
            break

    def _infer_task_id(self, parameters: dict[str, Any]) -> int | None:
        if not parameters:
            return None

        if "task_id" in parameters:
            try:
                return int(parameters["task_id"])
            except (TypeError, ValueError):
                pass

        tags = parameters.get("tags")
        if isinstance(tags, list):
            for tag in tags:
                match = re.search(r"task_(\d+)", str(tag))
                if match:
                    return int(match.group(1))

        title = parameters.get("title")
        if isinstance(title, str):
            match = re.search(r"任务\s*(\d+)", title)
            if match:
                return int(match.group(1))

        return None

    def _extract_note_id(self, response: str) -> str | None:
        if not response:
            return None
        match = re.search(r"ID:\s*([^\n]+)", response)
        if match:
            return match.group(1).strip()

        try:
            import json
            data = json.loads(response)
            return data.get("note_id")
        except (json.JSONDecodeError, TypeError):
            pass

        return None


class ToolEventCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that records tool calls into the tracker."""

    def __init__(self, tracker: ToolCallTracker) -> None:
        self._tracker = tracker

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", kwargs.get("name", "unknown"))
        logger.debug("Tool started: %s", tool_name)

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        serialized = kwargs.get("serialized", {})
        tool_name = serialized.get("name", "unknown")
        input_str = kwargs.get("input_str", "")

        parsed_parameters: dict[str, Any] = {}
        if isinstance(input_str, dict):
            parsed_parameters = input_str
        elif isinstance(input_str, str):
            try:
                import json
                parsed_parameters = json.loads(input_str)
            except (json.JSONDecodeError, TypeError):
                parsed_parameters = {"raw_input": input_str}

        self._tracker.record_tool_call(
            tool_name=tool_name,
            raw_parameters=str(input_str),
            parsed_parameters=parsed_parameters,
            result=str(output),
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        serialized = kwargs.get("serialized", {})
        tool_name = serialized.get("name", "unknown")
        logger.error("Tool error: %s - %s", tool_name, error)
