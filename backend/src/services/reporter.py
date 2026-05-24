from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel

from config import Configuration
from models import SummaryState
from prompts import report_writer_prompt_template
from services.text_processing import strip_tool_calls
from utils import strip_thinking_tokens


class ReportingService:
    """Generates the final structured report using LangChain LLM."""

    def __init__(self, llm: BaseChatModel, config: Configuration) -> None:
        self._llm = llm
        self._config = config

    def generate_report(self, state: SummaryState) -> str:
        tasks_block = []
        for task in state.todo_items:
            summary_block = task.summary or "暂无可用信息"
            sources_block = task.sources_summary or "暂无来源"
            tasks_block.append(
                f"### 任务 {task.id}: {task.title}\n"
                f"- 任务目标：{task.intent}\n"
                f"- 检索查询：{task.query}\n"
                f"- 执行状态：{task.status}\n"
                f"- 任务总结：\n{summary_block}\n"
                f"- 来源概览：\n{sources_block}\n"
            )

        note_references = []
        for task in state.todo_items:
            if task.note_id:
                note_references.append(
                    f"- 任务 {task.id}《{task.title}》：note_id={task.note_id}"
                )

        notes_section = "\n".join(note_references) if note_references else "- 暂无可用任务笔记"

        read_template = json.dumps({"action": "read", "note_id": "<note_id>"}, ensure_ascii=False)
        create_conclusion_template = json.dumps(
            {
                "action": "create",
                "title": f"研究报告：{state.research_topic}",
                "note_type": "conclusion",
                "tags": ["deep_research", "report"],
                "content": "请在此沉淀最终报告要点",
            },
            ensure_ascii=False,
        )

        messages = report_writer_prompt_template.format_messages(
            research_topic=state.research_topic,
            tasks_block="".join(tasks_block),
            notes_section=notes_section,
            read_template=read_template,
            create_conclusion_template=create_conclusion_template,
        )

        response = self._llm.invoke(messages)
        report_text = response.content.strip()

        if self._config.strip_thinking_tokens:
            report_text = strip_thinking_tokens(report_text)

        report_text = strip_tool_calls(report_text).strip()

        return report_text or "报告生成失败，请检查输入。"
