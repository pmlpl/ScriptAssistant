"""P3 出图端点：角色图 / 镜头图（可重抽）/ 资产列表与文件 / 基准图 / 手动导入。契约见 docs/04。全异步。"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.comfy.client import ComfyClient, comfy_http_error, get_comfy
from app.database import get_db
from app.models.schemas import (
    AssetListResponse,
    AssetOut,
    BatchGenerateRequest,
    CharacterRefRequest,
    GenerateRequest,
)
from app.models.tables import Asset, Character, Project, Scene, Shot
from app.services import batch_service, image_service
from app.services.image_service import generate_character, generate_shot
from app.services.prompt_factory import involved_characters

router = APIRouter()

_ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def asset_out(asset: Asset) -> AssetOut:
    out = AssetOut.model_validate(asset)
    out.url = f"/api/assets/{asset.id}/file"
    return out


@router.post("/characters/{character_id}/generate")
async def character_generate(
    character_id: int,
    body: GenerateRequest,
    portrait: bool = False,
    adopt: bool = False,
    db: AsyncSession = Depends(get_db),
    comfy: ComfyClient = Depends(get_comfy),
):
    """出角色图（默认三视图立绘）。portrait=true 出单人参考图，专供 IP-Adapter 锁人脸。

    P13.1：已有参考图时，新图只是**候选**，不自动替换（adopt=true 才替换）。
    """
    char = await db.get(Character, character_id)
    if char is None:
        raise HTTPException(status_code=404, detail="character not found")
    project = await db.get(Project, char.project_id)
    try:
        result = await generate_character(
            db, comfy, char, project, seed=body.seed, dry_run=body.dry_run,
            template_name=body.template, portrait=portrait, adopt=adopt or None,
        )
    except Exception as exc:
        raise comfy_http_error(exc)
    if result["dry_run"]:
        return result
    out = asset_out(result["asset"])
    if portrait:
        # 额外带上「这张是候选还是已采用」——AssetOut 是共用 schema，不为它加字段，
        # 这里返回 dict（端点没声明 response_model，前端按字段读，多几个键不影响）
        payload = out.model_dump()
        payload.update(
            {
                "portrait_adopted": result.get("portrait_adopted"),
                "candidate_portrait_asset_id": result.get("candidate_portrait_asset_id"),
                "portrait_asset_id": result.get("portrait_asset_id"),
            }
        )
        return payload
    return out


@router.post("/shots/{shot_id}/generate")
async def shot_generate(
    shot_id: int,
    body: GenerateRequest,
    db: AsyncSession = Depends(get_db),
    comfy: ComfyClient = Depends(get_comfy),
):
    """出镜头图；再次调用即重抽（旧图保留在 assets）。character_ids 指定涉及角色。"""
    shot = await db.get(Shot, shot_id)
    if shot is None:
        raise HTTPException(status_code=404, detail="shot not found")
    scene = await db.get(Scene, shot.scene_id)
    project = await db.get(Project, scene.project_id)
    characters = list(
        (await db.execute(select(Character).where(Character.project_id == project.id))).scalars().all()
    )
    chosen = involved_characters(shot, characters, body.character_ids)
    try:
        result = await generate_shot(
            db, comfy, shot, project, chosen, seed=body.seed, dry_run=body.dry_run, template_name=body.template
        )
    except Exception as exc:
        raise comfy_http_error(exc)
    if result["dry_run"]:
        return result
    return asset_out(result["asset"])


@router.get("/projects/{project_id}/assets", response_model=AssetListResponse)
async def project_assets(
    project_id: int,
    kind: str | None = None,
    ref_id: int | None = None,
    db: AsyncSession = Depends(get_db),
):
    """项目资产列表（出图历史，重抽的旧图都在）。按 id 倒序。"""
    q = select(Asset).where(Asset.project_id == project_id)
    if kind:
        q = q.where(Asset.kind == kind)
    if ref_id is not None:
        q = q.where(Asset.ref_id == ref_id)
    q = q.order_by(Asset.id.desc())
    rows = (await db.execute(q)).scalars().all()
    return AssetListResponse(assets=[asset_out(a) for a in rows])


@router.get("/assets/{asset_id}/file")
async def asset_file(asset_id: int, db: AsyncSession = Depends(get_db)):
    """取图片文件。"""
    asset = await db.get(Asset, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    path = image_service.assets_root() / asset.file_path
    if not path.is_file():
        raise HTTPException(status_code=410, detail="文件不存在（可能被手动移动或清理）")
    return FileResponse(path)


@router.post("/characters/{character_id}/ref")
async def character_ref(
    character_id: int, body: CharacterRefRequest, db: AsyncSession = Depends(get_db)
):
    """把某张角色图选为角色卡基准图（ref_asset_id）。"""
    char = await db.get(Character, character_id)
    if char is None:
        raise HTTPException(status_code=404, detail="character not found")
    asset = await db.get(Asset, body.asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    if asset.project_id != char.project_id or asset.kind != "character" or asset.ref_id != char.id:
        raise HTTPException(status_code=409, detail="asset 不是该角色出过的角色图")
    char.ref_asset_id = asset.id
    await db.commit()
    return {"character_id": char.id, "ref_asset_id": asset.id}


@router.post("/characters/{character_id}/portrait")
async def character_portrait(
    character_id: int, body: CharacterRefRequest, db: AsyncSession = Depends(get_db)
):
    """把某张角色图选为 IP-Adapter 锁脸用的参考像（portrait_asset_id）。

    P11：重出 portrait 后要能「挑一张」——出了几张候选，得能指定哪张当参考像。
    """
    char = await db.get(Character, character_id)
    if char is None:
        raise HTTPException(status_code=404, detail="character not found")
    asset = await db.get(Asset, body.asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    if asset.project_id != char.project_id or asset.kind != "character" or asset.ref_id != char.id:
        raise HTTPException(status_code=409, detail="asset 不是该角色出过的角色图")
    char.portrait_asset_id = asset.id
    await db.commit()
    return {"character_id": char.id, "portrait_asset_id": asset.id}


@router.post("/assets/import", status_code=201)
async def asset_import(
    project_id: int = Form(...),
    kind: str = Form(...),
    ref_id: int = Form(...),
    file: UploadFile = File(...),
    prompt: str = Form(""),
    db: AsyncSession = Depends(get_db),
):
    """离线兜底闭环：ComfyUI 手动出的图登记进 assets（文件落 data/assets/{project_id}/）。"""
    if kind not in ("character", "shot"):
        raise HTTPException(status_code=422, detail="kind 只能是 character / shot")
    if await db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in _ALLOWED_EXT:
        raise HTTPException(status_code=422, detail=f"只支持 {sorted(_ALLOWED_EXT)}")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=422, detail="空文件")
    rel_dir = Path("data") / "assets" / str(project_id)
    root = image_service.assets_root()
    (root / rel_dir).mkdir(parents=True, exist_ok=True)
    rel_path = rel_dir / f"{kind}_{ref_id}_manual_{int(time.time())}{ext}"
    (root / rel_path).write_bytes(data)
    asset = Asset(
        project_id=project_id, kind=kind, ref_id=ref_id, file_path=rel_path.as_posix(),
        prompt=prompt, seed=None, template_name="manual", meta={"imported": True},
    )
    db.add(asset)
    await db.commit()
    await db.refresh(asset)
    return asset_out(asset)


# ---- P4 批量出图 ----
@router.post("/projects/{project_id}/generate_batch")
async def generate_batch(
    project_id: int,
    body: BatchGenerateRequest,
    db: AsyncSession = Depends(get_db),
    comfy: ComfyClient = Depends(get_comfy),
):
    """整场景 / 整项目批量出图（202 后台串行）。进度走 GET .../batch_jobs/{job_id}。

    404 项目不存在 / scene 不属于该项目；409 已有进行中任务；422 scope=scene 缺 scene_id。
    """
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    if body.scope == "scene":
        if body.scene_id is None:
            raise HTTPException(status_code=422, detail="scope=scene 时必须传 scene_id")
        scene = await db.get(Scene, body.scene_id)
        if scene is None or scene.project_id != project_id:
            raise HTTPException(status_code=404, detail="scene not found in this project")
    try:
        job = await batch_service.start_batch(
            project_id, body.scope, body.scene_id, body.force, comfy
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return JSONResponse(status_code=202, content=batch_service.job_out(job))


@router.get("/projects/{project_id}/batch_jobs")
async def batch_job_list(project_id: int):
    """该项目全部批量出图任务（创建时间倒序）。前端刷新页面后由此恢复进行中任务的轮询。"""
    return [batch_service.job_out(j) for j in batch_service.list_jobs(project_id)]


@router.get("/projects/{project_id}/batch_jobs/{job_id}")
async def batch_job_status(project_id: int, job_id: str):
    """批量出图任务进度（轮询用）；未知任务 404。"""
    job = batch_service.get_job(job_id)
    if job is None or job["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="batch job not found")
    return batch_service.job_out(job)
