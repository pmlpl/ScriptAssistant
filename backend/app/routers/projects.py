"""项目端点：项目、扩写（SSE）、拆分、分镜表 + P2 角色提取/澄清 + P4 导出 + P4.3 对话消息。契约见 docs/04。全异步。"""
import asyncio
import json
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.schemas import (
    CharacterListResponse,
    CharacterOut,
    ChatMessageCreate,
    ChatMessageListResponse,
    ChatMessageOut,
    ChatRequest,
    ClarifyRequest,
    ExpandRequest,
    IntentRequest,
    ProjectCreate,
    ProjectOut,
    ProjectPatch,
    SceneOut,
    StoryboardResponse,
)
from app.models.tables import Asset, Project, ScriptVersion
from app.services.character_service import extract_characters, get_characters
from app.services.chat_log import add_message, list_messages, log_event
from app.services.chat_service import chat_reply_stream
from app.services.intent import classify, is_cancel, is_confirm
from app.services.clarify import clarify_stream
from app.services.creative_engine import (
    expand_idea_stream,
    get_storyboard,
    split_scenes_stream,
)
from app.services.exporter import export_project
from app.services.llm_client import get_llm


def _sse_format(event: dict) -> str:
    """统一 SSE 帧：data 一律 JSON 编码（token/问题可含换行，裸写会破帧）。"""
    return (
        f"event: {event['event']}\n"
        f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
    )

router = APIRouter()


async def _get_project_or_404(db: AsyncSession, project_id: int) -> Project:
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    return project


@router.get("/projects", response_model=list[ProjectOut])
async def list_projects(db: AsyncSession = Depends(get_db)) -> list[Project]:
    result = await db.execute(select(Project).order_by(Project.id.desc()))
    return list(result.scalars().all())


@router.post("/projects", response_model=ProjectOut, status_code=201)
async def create_project(
    body: ProjectCreate, db: AsyncSession = Depends(get_db)
) -> Project:
    project = Project(name=body.name, idea=body.idea, style_config=body.style_config)
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return project


@router.patch("/projects/{project_id}", response_model=ProjectOut)
async def patch_project(
    project_id: int, body: ProjectPatch, db: AsyncSession = Depends(get_db)
) -> Project:
    """部分更新（P4.4 设置页）：name / style_config（整体替换）。未知项目 404；空 body 422。"""
    project = await _get_project_or_404(db, project_id)
    if body.name is not None:
        project.name = body.name
    if body.style_config is not None:
        project.style_config = body.style_config
    await db.commit()
    await db.refresh(project)
    return project


@router.post("/projects/{project_id}/intent")
async def route_intent(project_id: int, body: IntentRequest, db: AsyncSession = Depends(get_db)):
    """意图路由（P4.4，纯规则零 LLM）：对话输入 → chat / expand / revise / unclear + needs_confirm。
    has_script = 项目已有剧本版本（决定「优化」类输入是修订还是新扩写）。"""
    await _get_project_or_404(db, project_id)
    has_script = await db.scalar(
        select(ScriptVersion.id).where(ScriptVersion.project_id == project_id).limit(1)
    ) is not None
    result = classify(body.text, has_script)
    return {
        **result,
        "has_script": has_script,
        "is_confirm": is_confirm(body.text),
        "is_cancel": is_cancel(body.text),
    }


@router.post("/projects/{project_id}/expand")
async def expand(
    project_id: int,
    db: AsyncSession = Depends(get_db),
    llm=Depends(get_llm),
    body: ExpandRequest | None = None,
):
    """灵感 → 完整剧本（SSE 流式：token* / done）。

    P4.3：body.idea（对话框输入原文）只进对话日志；扩写输入仍是 project.idea + 澄清问答。
    模型最终失败 → error 事件（此前只是断流，前端气泡停在流式态）+ 对话日志记错。
    """
    project = await _get_project_or_404(db, project_id)
    request_text = body.idea if body else None
    use_reference = bool(body and body.use_reference)
    if use_reference and not await db.scalar(
        select(ScriptVersion.id).where(ScriptVersion.project_id == project_id).limit(1)
    ):
        raise HTTPException(status_code=409, detail="该项目还没有剧本版本，无法引用上一版")

    async def gen():
        try:
            async for event in expand_idea_stream(
                llm, db, project, request_text=request_text, use_reference=use_reference
            ):
                yield _sse_format(event)
        except asyncio.CancelledError:
            raise  # 客户端断开：不伪装成错误
        except Exception as e:  # noqa: BLE001 - 重试耗尽等最终失败
            await log_event(project_id, "assistant", f"扩写失败：{e}", "error")
            yield _sse_format({"event": "error", "data": {"detail": str(e)}})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/projects/{project_id}/chat")
async def chat_reply(
    project_id: int,
    body: ChatRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    llm=Depends(get_llm),
):
    """对话助手（SSE）：读项目数据 + 动作工具（搭工作流/出图）；不改剧本。"""
    project = await _get_project_or_404(db, project_id)
    comfy = getattr(request.app.state, "comfy", None)
    forge = getattr(request.app.state, "forge", None)

    async def gen():
        try:
            async for event in chat_reply_stream(
                llm, db, project, body.text, comfy=comfy, forge=forge
            ):
                yield _sse_format(event)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - 模型失败兜底
            await log_event(project_id, "assistant", f"回答失败：{e}", "error")
            yield _sse_format({"event": "error", "data": {"detail": str(e)}})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/projects/{project_id}/split")
async def split(
    project_id: int, db: AsyncSession = Depends(get_db), llm=Depends(get_llm)
):
    """最新剧本版本 → 场景/分镜落库（覆盖式重建）。P4 起改 SSE：
    progress(requesting/saving) → done（data=旧同步契约同构 {scenes:[...]} + text 展示文案）。
    无剧本版本 409（预检同步返回）；流中途 LLM 失败断流（与 expand 一致）。
    P4.3：终态（done / error）写对话日志。
    """
    project = await _get_project_or_404(db, project_id)
    has_script = await db.scalar(
        select(ScriptVersion.id)
        .where(ScriptVersion.project_id == project_id)
        .limit(1)
    )
    if has_script is None:
        raise HTTPException(status_code=409, detail="该项目还没有剧本版本，请先调用 expand")

    async def gen():
        try:
            async for event in split_scenes_stream(llm, db, project):
                if event["event"] == "done":
                    await log_event(project_id, "system", event["data"]["text"], "done")
                yield _sse_format(event)
        except asyncio.CancelledError:
            raise
        except ValueError as e:
            await log_event(project_id, "system", f"拆分失败：{e}", "error")
            yield _sse_format({"event": "error", "data": {"detail": str(e)}})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/projects/{project_id}/storyboard", response_model=StoryboardResponse)
async def storyboard(project_id: int, db: AsyncSession = Depends(get_db)):
    """完整分镜表（场景 + 镜头 + 状态 + 每镜最新出图 url）。"""
    project = await _get_project_or_404(db, project_id)
    scenes = await get_storyboard(db, project_id)
    shot_count = sum(len(s.shots) for s in scenes)
    # 每镜最新一张镜头图（id 降序首个命中即最新），前端分镜卡片直接显示缩略图
    rows = (
        await db.execute(
            select(Asset)
            .where(Asset.project_id == project_id, Asset.kind == "shot")
            .order_by(Asset.id.desc())
        )
    ).scalars().all()
    latest: dict[int, int] = {}
    for a in rows:
        latest.setdefault(a.ref_id, a.id)
    out_scenes = []
    for s in scenes:
        so = SceneOut.model_validate(s)
        for shot in so.shots:
            aid = latest.get(shot.id)
            if aid:
                shot.asset_id = aid
                shot.asset_url = f"/api/assets/{aid}/file"
        out_scenes.append(so)
    return StoryboardResponse(
        project_id=project_id,
        status=project.status,
        scene_count=len(scenes),
        shot_count=shot_count,
        scenes=out_scenes,
    )


@router.get("/projects/{project_id}/script")
async def get_script(
    project_id: int, version: int | None = None, db: AsyncSession = Depends(get_db)
):
    """剧本全文。缺省=最新版本；version=n 指定版本（版本对比用）。未扩写时字段为 null。"""
    project = await _get_project_or_404(db, project_id)
    q = select(ScriptVersion).where(ScriptVersion.project_id == project_id)
    if version is not None:
        q = q.where(ScriptVersion.version == version)
    q = q.order_by(ScriptVersion.version.desc()).limit(1)
    sv = await db.scalar(q)
    if sv is None:
        return {"version": None, "content": None, "created_at": None}
    return {"version": sv.version, "content": sv.content, "created_at": sv.created_at}


@router.get("/projects/{project_id}/scripts")
async def list_scripts(project_id: int, db: AsyncSession = Depends(get_db)):
    """剧本版本列表（不含全文，倒序；版本对比选择器用）。"""
    project = await _get_project_or_404(db, project_id)
    rows = await db.execute(
        select(
            ScriptVersion.version,
            ScriptVersion.content,
            ScriptVersion.created_at,
        )
        .where(ScriptVersion.project_id == project_id)
        .order_by(ScriptVersion.version.desc())
    )
    return {
        "versions": [
            {"version": v, "length": len(c or ""), "created_at": t}
            for v, c, t in rows.all()
        ]
    }


# ---- P2 角色链路 ----
@router.post("/projects/{project_id}/characters/extract", response_model=CharacterListResponse)
async def extract_project_characters(
    project_id: int, db: AsyncSession = Depends(get_db), llm=Depends(get_llm)
):
    """从最新剧本提取角色，覆盖式落 characters 表。"""
    project = await _get_project_or_404(db, project_id)
    try:
        chars = await extract_characters(llm, db, project)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    await log_event(
        project_id, "system", f"已提取 {len(chars)} 个角色，开始逐个澄清", "done",
        {"count": len(chars)},
    )
    return CharacterListResponse(characters=[CharacterOut.model_validate(c) for c in chars])


@router.get("/projects/{project_id}/characters", response_model=CharacterListResponse)
async def list_project_characters(project_id: int, db: AsyncSession = Depends(get_db)):
    await _get_project_or_404(db, project_id)
    chars = await get_characters(db, project_id)
    return CharacterListResponse(characters=[CharacterOut.model_validate(c) for c in chars])


@router.post("/projects/{project_id}/clarify")
async def clarify(
    project_id: int,
    body: ClarifyRequest,
    db: AsyncSession = Depends(get_db),
    llm=Depends(get_llm),
):
    """澄清回路（SSE：question* / done）。topic=character:{id} 时校验角色归属。
    P4.3：问答与结果由服务层写对话日志；目标不存在等 ValueError → error 事件 + 日志记错。"""
    project = await _get_project_or_404(db, project_id)

    async def gen():
        try:
            async for event in clarify_stream(llm, db, project, body.topic, body.answer):
                yield _sse_format(event)
        except asyncio.CancelledError:
            raise
        except ValueError as e:
            await log_event(project_id, "assistant", f"澄清失败：{e}", "error",
                            {"topic": body.topic})
            yield _sse_format({"event": "error", "data": {"detail": str(e)}})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---- P4.3 对话消息 ----
@router.get("/projects/{project_id}/chat_messages", response_model=ChatMessageListResponse)
async def list_chat_messages(
    project_id: int,
    after_id: int | None = None,
    db: AsyncSession = Depends(get_db),
):
    """项目对话回放（id 升序 = 写入顺序）。after_id 增量拉取。"""
    await _get_project_or_404(db, project_id)
    rows = await list_messages(db, project_id, after_id)
    return ChatMessageListResponse(messages=[ChatMessageOut.model_validate(m) for m in rows])


@router.post("/projects/{project_id}/chat_messages", response_model=ChatMessageOut, status_code=201)
async def create_chat_message(
    project_id: int, body: ChatMessageCreate, db: AsyncSession = Depends(get_db)
):
    """前端本地消息补录（闲聊守门 / 客户端错误）。后端流程消息由服务层写入，不走这里。"""
    await _get_project_or_404(db, project_id)
    msg = await add_message(db, project_id, body.role, body.text, body.kind, body.meta)
    await db.commit()
    await db.refresh(msg)  # server_default 列（created_at）MySQL 下必须 refresh
    return msg


# ---- P4 导出 ----
def _zip_iter(path, chunk_size: int = 256 * 1024):
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            yield chunk


@router.post("/projects/{project_id}/export")
async def export(project_id: int, db: AsyncSession = Depends(get_db)):
    """导出漫剧包 zip（图按序编号 + script.md + storyboard.md + report.json）。

    流式直下：zip 写系统临时目录，响应发送完由 BackgroundTask 删除（不留盘）。
    缺剧本 / 缺分镜 → 409；未知项目 404。
    """
    project = await _get_project_or_404(db, project_id)
    try:
        zip_path, _report = await export_project(db, project)
    except LookupError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    filename = quote(f"{project.name}-漫剧包.zip")
    return StreamingResponse(
        _zip_iter(zip_path),
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
        },
        background=BackgroundTask(zip_path.unlink, missing_ok=True),
    )
