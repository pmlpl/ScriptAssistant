"""P5.1 工作流资产端点：列表/详情/新建/改参/启用/复制/删除/重出样图。契约见 docs/04。"""
import json
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.comfy.client import ComfyClient, comfy_http_error, get_comfy
from app.comfy.ui_export import to_ui_workflow
from app.database import get_db
from app.forge.forge import Forge
from app.models.tables import Project
from app.routers.comfy import get_forge
from app.services import workflow_assets as assets

router = APIRouter()


class WorkflowCreate(BaseModel):
    project_id: int | None = None
    name: str = Field(min_length=1, max_length=64)
    kind: str = Field(pattern="^(character|shot)$")
    mode: str | None = Field(default=None, pattern="^(txt2img|hires|hires_regions|dynamic_mask)$")
    spec: dict[str, Any]
    default_negative: str = ""
    source: str = Field(default="manual", pattern="^(rule|llm|manual)$")
    sample_file: str = ""


class WorkflowPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    spec: dict[str, Any] | None = None
    mode: str | None = Field(default=None, pattern="^(txt2img|hires|hires_regions|dynamic_mask)$")


class ActivateBody(BaseModel):
    active: bool = True


class DuplicateBody(BaseModel):
    project_id: int | None = None
    name: str | None = Field(default=None, max_length=64)


class SampleBody(BaseModel):
    seed: int | None = None


async def _get_or_404(db: AsyncSession, workflow_id: int):
    wf = await assets.get_workflow(db, workflow_id)
    if wf is None:
        raise HTTPException(status_code=404, detail=f"工作流 {workflow_id} 不存在")
    return wf


async def _check_project(db: AsyncSession, project_id: int | None) -> None:
    if project_id is None:
        return
    if await db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")


@router.get("/workflows")
async def list_workflows(
    project_id: int | None = None, kind: str | None = None, db: AsyncSession = Depends(get_db)
):
    rows = await assets.list_workflows(db, project_id, kind)
    return {"workflows": [assets.summarize(w) for w in rows]}


@router.get("/workflows/{workflow_id}")
async def get_workflow(workflow_id: int, db: AsyncSession = Depends(get_db)):
    wf = await _get_or_404(db, workflow_id)
    return {**assets.summarize(wf), "spec": wf.spec, "graph": wf.graph}


@router.get("/workflows/{workflow_id}/ui.json")
async def export_ui_workflow(
    workflow_id: int,
    db: AsyncSession = Depends(get_db),
    comfy: ComfyClient = Depends(get_comfy),
):
    """导出成 ComfyUI 界面可直接打开的工作流文件（P6.2）。

    出图链路仍走 API 格式；这份只是给人看的可编辑副本。节点规格以实机 /object_info 为准，
    ComfyUI 不在线时无法导出（缺规格就不知道 widget 顺序）。
    """
    wf = await _get_or_404(db, workflow_id)
    try:
        object_info = await comfy.object_info()
    except Exception as exc:  # noqa: BLE001 - ComfyUI 各类异常统一映射
        raise comfy_http_error(exc)
    spec = dict(wf.spec or {})
    try:
        ui = to_ui_workflow(
            wf.graph or {},
            object_info,
            numeric={
                "seed": spec.get("seed", 1),
                "width": spec.get("width", 832),
                "height": spec.get("height", 1216),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    filename = quote(f"{wf.name}.json")
    return Response(
        content=json.dumps(ui, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"},
    )


@router.post("/workflows", status_code=201)
async def create_workflow(body: WorkflowCreate, db: AsyncSession = Depends(get_db)):
    await _check_project(db, body.project_id)
    try:
        wf = await assets.create_workflow(
            db,
            project_id=body.project_id,
            name=body.name,
            kind=body.kind,
            spec=body.spec,
            mode=body.mode,
            default_negative=body.default_negative,
            source=body.source,
            sample_file=body.sample_file,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    await db.commit()
    return assets.summarize(wf)


@router.patch("/workflows/{workflow_id}")
async def patch_workflow(workflow_id: int, body: WorkflowPatch, db: AsyncSession = Depends(get_db)):
    wf = await _get_or_404(db, workflow_id)
    try:
        wf = await assets.update_workflow(db, wf, name=body.name, spec=body.spec, mode=body.mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    await db.commit()
    return assets.summarize(wf)


@router.post("/workflows/{workflow_id}/activate")
async def activate_workflow(
    workflow_id: int, body: ActivateBody, db: AsyncSession = Depends(get_db)
):
    wf = await _get_or_404(db, workflow_id)
    wf = await assets.set_active(db, wf, body.active)
    await db.commit()
    return assets.summarize(wf)


@router.post("/workflows/{workflow_id}/duplicate", status_code=201)
async def duplicate_workflow(
    workflow_id: int, body: DuplicateBody, db: AsyncSession = Depends(get_db)
):
    wf = await _get_or_404(db, workflow_id)
    await _check_project(db, body.project_id)
    try:
        copy = await assets.duplicate_workflow(
            db, wf, target_project_id=body.project_id, name=body.name
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    await db.commit()
    return assets.summarize(copy)


@router.delete("/workflows/{workflow_id}", status_code=204)
async def delete_workflow(workflow_id: int, db: AsyncSession = Depends(get_db)):
    wf = await _get_or_404(db, workflow_id)
    await assets.delete_workflow(db, wf)
    await db.commit()
    return None


@router.post("/workflows/{workflow_id}/sample")
async def sample_workflow(
    workflow_id: int,
    body: SampleBody | None = None,
    db: AsyncSession = Depends(get_db),
    forge: Forge = Depends(get_forge),
):
    """用这份资产的参数真实出样图（ComfyUI），并记录 sample_file。"""
    wf = await _get_or_404(db, workflow_id)
    try:
        out = await forge.run_spec(
            dict(wf.spec or {}), wf.kind, wf.mode, seed=(body.seed if body else None)
        )
    except Exception as exc:  # noqa: BLE001 - ComfyUI 各类异常统一映射
        from app.routers.comfy import comfy_http_error

        raise comfy_http_error(exc)
    wf.sample_file = out["sample_file"]
    await db.commit()
    await db.refresh(wf)  # updated_at 是 server onupdate：不 refresh 读会 MissingGreenlet（docs/06）
    return {**assets.summarize(wf), "elapsed_sec": out["elapsed_sec"], "decision": out["decision"]}
