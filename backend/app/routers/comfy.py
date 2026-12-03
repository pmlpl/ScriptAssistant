"""P3 ComfyUI 端点：健康检查 + 工作流工坊（探测/下载/出样图/验收存模板）。契约见 docs/04。全异步。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.comfy.client import ComfyError, ComfyClient, comfy_http_error, get_comfy
from app.comfy.templates import list_templates
from app.database import get_db
from app.forge.catalog import TIER_LABELS, hardware_tier
from app.forge.forge import Forge
from app.forge.downloader import NeedsToken
from app.models.tables import Workflow

router = APIRouter()


def get_forge(request: Request) -> Forge:
    """FastAPI 依赖：从 app.state 取工坊（测试时可覆盖）。"""
    forge = getattr(request.app.state, "forge", None)
    if forge is None:
        raise HTTPException(status_code=503, detail="工作流工坊未初始化")
    return forge


@router.get("/comfy/health")
async def comfy_health(comfy: ComfyClient = Depends(get_comfy)):
    """ComfyUI 在线状态 + 硬件档位 + 已有模板。不在线返回 online=false（200），出图端点才 503。"""
    templates = list_templates()
    try:
        probe = await comfy.probe()
    except ComfyError as exc:
        return {"online": False, "base_url": comfy.base_url, "error": str(exc), "templates": templates}
    tier = hardware_tier(probe["vram_total"])
    return {**probe, "tier": tier, "tier_label": TIER_LABELS[tier], "templates": templates}


@router.get("/comfy/forge/probe")
async def forge_probe(comfy: ComfyClient = Depends(get_comfy), forge: Forge = Depends(get_forge)):
    """硬件 + 本地模型 + 本档位可下载清单（零 LLM）。"""
    try:
        return await forge.probe()
    except Exception as exc:
        raise comfy_http_error(exc)


class DownloadRequest(BaseModel):
    entry_id: str = Field(min_length=1)


@router.post("/comfy/forge/download", status_code=202)
async def forge_download(
    body: DownloadRequest, forge: Forge = Depends(get_forge)
):
    """后台下载清单条目到 ComfyUI models 目录（断点续传、进度可查）。"""
    try:
        job = forge.start_download(body.entry_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=422, detail={"needs_token": True, "detail": str(exc)})
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return job.to_dict()


@router.get("/comfy/forge/jobs/{job_id}")
async def forge_job(job_id: str, forge: Forge = Depends(get_forge)):
    job = forge.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job.to_dict()


class ForgeRunRequest(BaseModel):
    kind: str = Field(pattern="^(character|shot)$")
    decider: str = Field(default="rule", pattern="^(rule|llm)$")
    feedback: str | None = None
    seed: int | None = None
    # P4.9：txt2img 单段（快）/ hires 两段高清 / hires_regions 两段+左右区域条件（双人镜头）
    mode: str = Field(default="txt2img", pattern="^(txt2img|hires|hires_regions)$")
    # rule 决策下显式指定本地模型；不传按架构/风格偏好挑
    model_id: str | None = None
    # 调参重出：叠在决策之上（width/height/steps/cfg/sampler/scheduler/upscale_by…）
    overrides: dict[str, Any] | None = None


@router.post("/comfy/forge/run")
async def forge_run(body: ForgeRunRequest, forge: Forge = Depends(get_forge)):
    """决策 → 构建 → 校验 → 真出样图。decider=llm 会发真实 DeepSeek 调用（用户点名才用）。"""
    try:
        return await forge.run(
            body.kind, body.decider, body.feedback, body.seed, body.overrides,
            body.mode, body.model_id,
        )
    except Exception as exc:
        raise comfy_http_error(exc)


class AcceptRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    kind: str = Field(pattern="^(character|shot)$")
    hardware_tier: str = "lite"
    decision: dict
    workflow: dict
    default_negative: str = ""
    sample_file: str | None = None
    project_id: int | None = None  # P5.1：不传 = 全局资产


@router.post("/comfy/forge/templates/accept")
async def forge_accept(
    body: AcceptRequest, forge: Forge = Depends(get_forge), db: AsyncSession = Depends(get_db)
):
    """用户验收样图 OK → 落文件模板 + 写入工作流资产库（同名同范围则更新）。"""
    try:
        path = forge.accept(
            body.name, body.kind, body.hardware_tier, body.decision, body.workflow,
            body.default_negative, body.sample_file,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    # P5.1：资产库同步（文件模板保留兼容旧路径；资产库才是可管理/可启用的那份）
    from app.services import workflow_assets as assets

    mode = assets.infer_mode(body.workflow)
    q = select(Workflow).where(Workflow.name == body.name, Workflow.kind == body.kind)
    q = q.where(Workflow.project_id.is_(None)) if body.project_id is None else q.where(
        Workflow.project_id == body.project_id
    )
    wf = await db.scalar(q.limit(1))
    if wf is None:
        wf = await assets.create_workflow(
            db, project_id=body.project_id, name=body.name, kind=body.kind,
            spec=body.decision, mode=mode, graph=body.workflow,
            default_negative=body.default_negative,
            source=str(body.decision.get("source") or "manual"),
            sample_file=body.sample_file or "",
        )
    else:
        wf.mode = mode
        wf.spec = body.decision
        wf.graph = body.workflow
        wf.default_negative = body.default_negative
        wf.sample_file = body.sample_file or wf.sample_file
        wf.version = int(wf.version or 1) + 1
    await db.commit()
    return {
        "name": body.name,
        "path": str(path),
        "workflow_id": wf.id,
        "templates": list_templates(),
    }


@router.get("/comfy/forge/templates")
async def forge_templates():
    return {"templates": list_templates()}


@router.get("/comfy/forge/samples/{filename}")
async def forge_sample(filename: str, forge: Forge = Depends(get_forge)):
    """看工坊样图（验收前临时文件，验收后清理）。"""
    name = Path(filename).name
    if name != filename:
        raise HTTPException(status_code=404, detail="sample not found")
    path = forge.samples_dir / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="sample not found")
    return FileResponse(path, media_type="image/png")
