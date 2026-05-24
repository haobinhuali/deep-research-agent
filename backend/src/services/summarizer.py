from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Tuple

from langchain_core.language_models.chat_models import BaseChatModel

from config import Configuration
from models import SummaryState, TodoItem
from prompts import task_summarizer_prompt_template
from services.notes import build_note_guidance
from services.text_processing import strip_tool_calls
from utils import strip_thinking_tokens

THINK_START = "\u003cthink\u003e"
THINK_END = "\u003c/think\u003e"


class SummarizationService:
    """Handles synchronous and streaming task summarization using LangChain LLM."""

    def __init__(
        self,
        llm: BaseChatModel,
        config: Configuration,
    ) -> None:
        self._llm = llm
        self._config = config

    def summarize_task(self, state: SummaryState, task: TodoItem, context: str) -> str:
        messages = self._build_messages(state, task, context)

        response = self._llm.invoke(messages)
        summary_text = response.content.strip()

        if self._config.strip_thinking_tokens:
            summary_text = strip_thinking_tokens(summary_text)

        summary_text = strip_tool_calls(summary_text).strip()

        return summary_text or "暂无可用信息"

    def stream_task_summary(
        self, state: SummaryState, task: TodoItem, context: str
    ) -> Tuple[Iterator[str], Callable[[], str]]:
        messages = self._build_messages(state, task, context)
        remove_thinking = self._config.strip_thinking_tokens
        raw_buffer = ""
        visible_output = ""
        emit_index = 0

        def flush_visible() -> Iterator[str]:
            nonlocal emit_index, raw_buffer
            while True:
                start = raw_buffer.find(THINK_START, emit_index)
                if start == -1:
                    if emit_index < len(raw_buffer):
                        segment = raw_buffer[emit_index:]
                        emit_index = len(raw_buffer)
                        if segment:
                            yield segment
                    break

                if start > emit_index:
                    segment = raw_buffer[emit_index:start]
                    emit_index = start
                    if segment:
                        yield segment

                end = raw_buffer.find(THINK_END, start)
                if end == -1:
                    break
                emit_index = end + len(THINK_END)

        def generator() -> Iterator[str]:
            nonlocal raw_buffer, visible_output, emit_index
            try:
                for chunk in self._llm.stream(messages):
                    chunk_text = chunk.content
                    raw_buffer += chunk_text
                    if remove_thinking:
                        for segment in flush_visible():
                            visible_output += segment
                            if segment:
                                yield segment
                    else:
                        visible_output += chunk_text
                        if chunk_text:
                            yield chunk_text
            finally:
                if remove_thinking:
                    for segment in flush_visible():
                        visible_output += segment
                        if segment:
                            yield segment

        def get_summary() -> str:
            if remove_thinking:
                cleaned = strip_thinking_tokens(visible_output)
            else:
                cleaned = visible_output

            return strip_tool_calls(cleaned).strip()

        return generator(), get_summary

    def _build_messages(self, state: SummaryState, task: TodoItem, context: str) -> list:
        note_guidance = build_note_guidance(task)
        return task_summarizer_prompt_template.format_messages(
            research_topic=state.research_topic,
            task_title=task.title,
            task_intent=task.intent,
            task_query=task.query,
            context=context,
            note_guidance=note_guidance,
        )
