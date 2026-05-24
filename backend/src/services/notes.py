from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from models import TodoItem


class NoteManager:
    """Manages note persistence on the local filesystem."""

    def __init__(self, workspace: str) -> None:
        self._workspace = Path(workspace)
        self._workspace.mkdir(parents=True, exist_ok=True)

    def create_note(
        self,
        title: str,
        note_type: str = "general",
        tags: list[str] | None = None,
        content: str = "",
        task_id: int | None = None,
    ) -> dict[str, Any]:
        note_id = uuid.uuid4().hex[:12]
        filename = f"{note_id}.md"
        filepath = self._workspace / filename

        frontmatter = {
            "note_id": note_id,
            "title": title,
            "note_type": note_type,
            "tags": tags or [],
            "task_id": task_id,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }

        lines = ["---"]
        lines.append(json.dumps(frontmatter, ensure_ascii=False, indent=2))
        lines.append("---")
        lines.append("")
        lines.append(content)
        filepath.write_text("\n".join(lines), encoding="utf-8")

        return {
            "status": "created",
            "note_id": note_id,
            "title": title,
            "note_type": note_type,
            "path": str(filepath),
        }

    def read_note(self, note_id: str) -> dict[str, Any]:
        filepath = self._workspace / f"{note_id}.md"
        if not filepath.exists():
            return {"status": "error", "message": f"Note {note_id} not found"}

        raw = filepath.read_text(encoding="utf-8")
        frontmatter, content = self._parse_note(raw)

        return {
            "status": "ok",
            "note_id": note_id,
            "path": str(filepath),
            **frontmatter,
            "content": content,
        }

    def update_note(
        self,
        note_id: str,
        title: str | None = None,
        note_type: str | None = None,
        tags: list[str] | None = None,
        content: str | None = None,
        task_id: int | None = None,
    ) -> dict[str, Any]:
        filepath = self._workspace / f"{note_id}.md"
        if not filepath.exists():
            return {"status": "error", "message": f"Note {note_id} not found"}

        raw = filepath.read_text(encoding="utf-8")
        frontmatter, existing_content = self._parse_note(raw)

        if title is not None:
            frontmatter["title"] = title
        if note_type is not None:
            frontmatter["note_type"] = note_type
        if tags is not None:
            frontmatter["tags"] = tags
        if task_id is not None:
            frontmatter["task_id"] = task_id
        frontmatter["updated_at"] = datetime.now().isoformat()

        final_content = content if content is not None else existing_content

        lines = ["---"]
        lines.append(json.dumps(frontmatter, ensure_ascii=False, indent=2))
        lines.append("---")
        lines.append("")
        lines.append(final_content)
        filepath.write_text("\n".join(lines), encoding="utf-8")

        return {
            "status": "updated",
            "note_id": note_id,
            "title": frontmatter.get("title", ""),
            "path": str(filepath),
        }

    def _parse_note(self, raw: str) -> tuple[dict[str, Any], str]:
        if not raw.startswith("---"):
            return {}, raw

        end = raw.find("---", 3)
        if end == -1:
            return {}, raw

        frontmatter_str = raw[3:end].strip()
        content = raw[end + 3:].strip()

        try:
            frontmatter = json.loads(frontmatter_str)
        except json.JSONDecodeError:
            frontmatter = {}

        return frontmatter, content


def create_note_tools(workspace: str | None):
    """Create LangChain note tools bound to a workspace directory."""
    if workspace is None:
        return []

    manager = NoteManager(workspace)

    @tool
    def note_create(
        title: str,
        note_type: str = "general",
        tags: str = "[]",
        content: str = "",
        task_id: int | None = None,
    ) -> str:
        """Create a new note. tags should be a JSON array string like '["tag1","tag2"]'."""
        parsed_tags = json.loads(tags) if isinstance(tags, str) else tags
        result = manager.create_note(
            title=title,
            note_type=note_type,
            tags=parsed_tags,
            content=content,
            task_id=task_id,
        )
        return json.dumps(result, ensure_ascii=False)

    @tool
    def note_read(note_id: str) -> str:
        """Read a note by its ID."""
        result = manager.read_note(note_id)
        return json.dumps(result, ensure_ascii=False)

    @tool
    def note_update(
        note_id: str,
        title: str | None = None,
        note_type: str | None = None,
        tags: str | None = None,
        content: str | None = None,
        task_id: int | None = None,
    ) -> str:
        """Update an existing note. tags should be a JSON array string like '["tag1","tag2"]'."""
        parsed_tags = json.loads(tags) if tags is not None else None
        result = manager.update_note(
            note_id=note_id,
            title=title,
            note_type=note_type,
            tags=parsed_tags,
            content=content,
            task_id=task_id,
        )
        return json.dumps(result, ensure_ascii=False)

    return [note_create, note_read, note_update]


def build_note_guidance(task: TodoItem) -> str:
    tags_list = ["deep_research", f"task_{task.id}"]
    tags_literal = json.dumps(tags_list, ensure_ascii=False)

    if task.note_id:
        read_payload = json.dumps({"action": "read", "note_id": task.note_id}, ensure_ascii=False)
        update_payload = json.dumps(
            {
                "action": "update",
                "note_id": task.note_id,
                "task_id": task.id,
                "title": f"任务 {task.id}: {task.title}",
                "note_type": "task_state",
                "tags": tags_list,
                "content": "请将本轮新增信息补充到任务概览中",
            },
            ensure_ascii=False,
        )

        return (
            "笔记协作指引：\n"
            f"- 当前任务笔记 ID：{task.note_id}。\n"
            f"- 在书写总结前必须调用：[TOOL_CALL:note:{read_payload}] 获取最新内容。\n"
            f"- 完成分析后调用：[TOOL_CALL:note:{update_payload}] 同步增量信息。\n"
            "- 更新时保持原有段落结构，新增内容请在对应段落中补充。\n"
            f"- 建议 tags 保持为 {tags_literal}，保证其他 Agent 可快速定位。\n"
            "- 成功同步到笔记后，再输出面向用户的总结。\n"
        )

    create_payload = json.dumps(
        {
            "action": "create",
            "task_id": task.id,
            "title": f"任务 {task.id}: {task.title}",
            "note_type": "task_state",
            "tags": tags_list,
            "content": "请记录任务概览、来源概览",
        },
        ensure_ascii=False,
    )

    return (
        "笔记协作指引：\n"
        f"- 当前任务尚未建立笔记，请先调用：[TOOL_CALL:note:{create_payload}]。\n"
        "- 创建成功后记录返回的 note_id，并在后续所有更新中复用。\n"
        "- 同步笔记后，再输出面向用户的总结。\n"
    )
