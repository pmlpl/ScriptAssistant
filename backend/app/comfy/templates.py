"""命名模板：backend/workflows/*.json。全异步项目中的纯同步文件读写。

模板不是人工预置的：由 forge/builder.py 的确定性构建器产出，用户在工坊里验收样图 OK 后
才 save_template 落盘；提交 ComfyUI 前 render() 替换占位符。

占位符（2026-12-01 P3 统一口径，见 docs/09 §2）：
  {{prompt}} {{negative}}  字符串替换
  {{seed}} {{width}} {{height}}  整值出现时替换为 int（节点输入是 INT）
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from app.config import BACKEND_DIR

PLACEHOLDERS = ("prompt", "negative", "seed", "width", "height", "prompt2", "prompt3")
_INT_PLACEHOLDERS = frozenset({"seed", "width", "height"})
_PATTERN = re.compile(r"\{\{(\w+)\}\}")

WORKFLOWS_DIR = BACKEND_DIR / "workflows"


class WorkflowTemplate(BaseModel):
    """模板文件格式（docs/09 §6）。workflow 为带占位符的 API 格式节点图。"""

    name: str
    kind: Literal["character", "shot"]
    hardware_tier: str
    created_at: str
    decision: dict[str, Any]  # 决策快照：模型/分辨率/采样参数/理由
    default_negative: str = ""
    workflow: dict[str, Any]


def workflows_dir() -> Path:
    return WORKFLOWS_DIR


def _safe_name(name: str) -> str:
    if not name or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError(f"非法模板名：{name!r}（只允许字母数字 _ -）")
    return name


def template_path(name: str) -> Path:
    return workflows_dir() / f"{_safe_name(name)}.json"


def list_templates() -> list[dict[str, str]]:
    """已有模板清单（按名字排序）。"""
    d = workflows_dir()
    if not d.exists():
        return []
    items = []
    for p in sorted(d.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items.append(
            {
                "name": str(data.get("name", p.stem)),
                "kind": str(data.get("kind", "")),
                "hardware_tier": str(data.get("hardware_tier", "")),
            }
        )
    return items


def load_template(name: str) -> WorkflowTemplate:
    path = template_path(name)
    if not path.exists():
        raise FileNotFoundError(f"模板不存在：{name}（已有：{[t['name'] for t in list_templates()]}）")
    return WorkflowTemplate.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_template(
    name: str, kind: str, hardware_tier: str, decision: dict, workflow: dict, default_negative: str = ""
) -> Path:
    """验收通过后落盘；同名覆盖（模板是当前定稿，历史版本不入库）。"""
    tpl = WorkflowTemplate(
        name=_safe_name(name),
        kind=kind,  # type: ignore[arg-type]
        hardware_tier=hardware_tier,
        created_at=datetime.now().isoformat(timespec="seconds"),
        decision=decision,
        default_negative=default_negative or str(decision.get("negative", "")),
        workflow=workflow,
    )
    path = template_path(tpl.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(tpl.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def used_placeholders(workflow: dict[str, Any]) -> set[str]:
    """模板用到的占位符名（出图前判断是不是区域条件模板）。"""
    return _used_names(workflow)


def render(workflow: dict[str, Any], **params: Any) -> dict[str, Any]:
    """替换占位符，返回新的节点图（不改原模板）。

    整值等于 {{seed}}/{{width}}/{{height}} → int；其余字符串内替换。
    缺参 / 渲染后残留占位符 → ValueError（不合法不出手）。
    """
    used = _used_names(workflow)
    unknown = sorted(set(used) - set(PLACEHOLDERS))
    if unknown:
        raise ValueError(f"模板含未知占位符：{unknown}")
    missing = [p for p in PLACEHOLDERS if p in used and p not in params]
    if missing:
        raise ValueError(f"模板缺少参数：{missing}")

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, str):
            m = _PATTERN.fullmatch(node.strip())
            if m and m.group(1) in _INT_PLACEHOLDERS:
                return int(params[m.group(1)])
            return _PATTERN.sub(lambda mm: str(params[mm.group(1)]), node)
        return node

    rendered = walk(workflow)
    leftover = _used_names(rendered)
    if leftover:
        raise ValueError(f"模板含未知占位符：{sorted(leftover)}")
    return rendered


def _used_names(workflow: Any) -> set[str]:
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str):
            found.update(_PATTERN.findall(node))

    walk(workflow)
    return found
