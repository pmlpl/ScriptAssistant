"""P13.3 流程动作工具化：扩写 / 提取角色 / 拆分镜 → 助手提议 → 用户确认 → 后台执行。

C 方案（全工具化）：意图路由不再决定「执行什么」，对话模型自己调 expand_script /
extract_characters / split_storyboard 发起提案；真正执行前必须由用户在确认卡上点「开始」
（POST approve），与 P7 安装确认同一套硬闸思路——模型拿不到执行权，只有提议权。

内存态（proposals/jobs），与 batch / install 同惯例：重启即清空，终态写对话日志留痕。
"""
from __future__ import annotations

import asyncio
import time
import uuid
from copy import deepcopy
from typing import Any

from app.database import SessionLocal  # 测试 monkeypatch flow_actions.SessionLocal 生效
from app.models.tables import Project

_KINDS = ("expand", "extract", "split")

PROPOSALS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
    """公开字段深拷贝（剔除 _task 等内部键）。"""
    return deepcopy({k: v for k, v in job.items() if not k.startswith("_")})


def propose(kind: str, project_id: int, params: dict | None = None, reason: str = "") -> dict[str, Any]:
    """助手侧唯一可见的动作：登记提案，不产生任何副作用。"""
    if kind not in _KINDS:
        raise ValueError(f"kind 只支持 {'/'.join(_KINDS)}，收到 {kind!r}")
    proposal = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "project_id": project_id,
        "params": params or {},
        "reason": (reason or "").strip()[:200],
        "status": "pending",
        "created_at": _now(),
    }
    PROPOSALS[proposal["id"]] = proposal
    return dict(proposal)


def get_proposal(proposal_id: str) -> dict[str, Any] | None:
    return PROPOSALS.get(proposal_id)


def reject(proposal_id: str) -> dict[str, Any]:
    proposal = PROPOSALS.get(proposal_id)
    if proposal is None:
        raise ValueError(f"提案 {proposal_id} 不存在或已过期")
    if proposal["status"] == "pending":
        proposal["status"] = "rejected"
    return dict(proposal)


def approve_and_start(proposal_id: str, llm) -> dict[str, Any]:
    """用户点「开始」→ 后台执行。同项目同类流程已有进行中任务 → ValueError。"""
    proposal = PROPOSALS.get(proposal_id)
    if proposal is None:
        raise ValueError(f"提案 {proposal_id} 不存在或已过期")
    if proposal["status"] != "pending":
        raise ValueError(f"提案已是 {proposal['status']}，不能重复确认")
    for job in JOBS.values():
        if (
            job["project_id"] == proposal["project_id"]
            and job["kind"] == proposal["kind"]
            and job["status"] in ("pending", "running")
        ):
            raise ValueError("该流程已在执行中，等它跑完再发起下一次")
    proposal["status"] = "approved"
    job: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "kind": proposal["kind"],
        "project_id": proposal["project_id"],
        "proposal_id": proposal["id"],
        "status": "pending",
        "progress": {"stage": "排队", "chars": 0, "message": ""},
        "result": None,
        "error": None,
        "created_at": _now(),
    }
    JOBS[job["id"]] = job
    job["_task"] = asyncio.create_task(_run(job, proposal, llm))
    return _snapshot(job)


def get_job(job_id: str, project_id: int | None = None) -> dict[str, Any] | None:
    job = JOBS.get(job_id)
    if job is None:
        return None
    if project_id is not None and job["project_id"] != project_id:
        return None
    return _snapshot(job)


async def _run(job: dict[str, Any], proposal: dict[str, Any], llm) -> None:
    job["status"] = "running"
    try:
        if proposal["kind"] == "expand":
            job["result"] = await _run_expand(job, proposal, llm)
        elif proposal["kind"] == "extract":
            job["result"] = await _run_extract(job, proposal, llm)
        else:
            job["result"] = await _run_split(job, proposal, llm)
        job["status"] = "done"
    except Exception as exc:  # noqa: BLE001 - 失败要能回报给用户
        job["status"] = "error"
        job["error"] = f"{type(exc).__name__}: {exc}"
        from app.services.chat_log import log_event

        log_event(proposal["project_id"], "system", f"{_LABELS[proposal['kind']]}失败：{exc}", "error")


_LABELS = {"expand": "扩写剧本", "extract": "提取角色", "split": "拆分镜"}


async def _run_expand(job: dict[str, Any], proposal: dict[str, Any], llm) -> dict[str, Any]:
    """复用 expand_idea_stream 的全部落库逻辑（版本自增 / 对话日志 / 澄清要素合并）。"""
    from app.services.creative_engine import expand_idea_stream

    params = proposal["params"]
    async with SessionLocal() as db:
        project = await db.get(Project, proposal["project_id"])
        if project is None:
            raise LookupError("项目不存在")
        result: dict[str, Any] = {}
        async for event in expand_idea_stream(
            llm, db, project,
            request_text=params.get("idea"),
            use_reference=bool(params.get("revise")),
        ):
            if event["event"] == "progress":
                job["progress"]["stage"] = str(event["data"].get("phase") or "")
                job["progress"]["message"] = str(event["data"].get("message") or "")
            elif event["event"] == "token":
                job["progress"]["chars"] += len(event["data"])
            elif event["event"] == "done":
                result = dict(event["data"])
        return result


async def _run_extract(job: dict[str, Any], proposal: dict[str, Any], llm) -> dict[str, Any]:
    """提取角色（覆盖式落 characters 表）；澄清问答仍由前端 clarifyLoop 驱动。"""
    from app.services.character_service import extract_characters
    from app.services.chat_log import log_event

    async with SessionLocal() as db:
        project = await db.get(Project, proposal["project_id"])
        if project is None:
            raise LookupError("项目不存在")
        job["progress"]["stage"] = "extracting"
        chars = await extract_characters(llm, db, project)
    await log_event(
        proposal["project_id"], "system",
        f"已提取 {len(chars)} 个角色，开始逐个澄清", "done", {"count": len(chars)},
    )
    return {"count": len(chars), "characters": [{"id": c.id, "name": c.name} for c in chars]}


async def _run_split(job: dict[str, Any], proposal: dict[str, Any], llm) -> dict[str, Any]:
    """覆盖式重建分镜；进度/结果与 split SSE 端点同构。"""
    from app.services.chat_log import log_event
    from app.services.creative_engine import split_scenes_stream

    async with SessionLocal() as db:
        project = await db.get(Project, proposal["project_id"])
        if project is None:
            raise LookupError("项目不存在")
        text = ""
        async for event in split_scenes_stream(llm, db, project):
            if event["event"] == "progress":
                job["progress"]["stage"] = str(event["data"].get("phase") or "")
                if event["data"].get("message"):
                    job["progress"]["message"] = str(event["data"]["message"])
            elif event["event"] == "done":
                text = str(event["data"].get("text") or "拆分完成")
                job["result"] = {"text": text}
    await log_event(proposal["project_id"], "system", text, "done")
    return {"text": text}


__all__ = ["approve_and_start", "get_job", "get_proposal", "propose", "reject"]
