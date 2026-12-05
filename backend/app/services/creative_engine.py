"""创作引擎：灵感扩写（expand）与场景/分镜拆分（split）。全异步。

P4 起 expand 会合并 script 澄清会话的已确认问答；split 改为 SSE 生成器
（progress → done），done.data 与旧同步契约同构。
注意：异步上下文里 relationship 惰性加载不可用，storyboard 用 selectinload 显式加载。
"""
import json
from collections.abc import AsyncIterator

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.schemas import SceneOut
from app.models.tables import Character, ChatMessage, Project, Scene, ScriptVersion, Shot
from app.services.context_prefix import build_shared_prefix
from app.services.llm_client import SYSTEM_EXPAND, SYSTEM_EXPAND_REVISE, LLMClient, SYSTEM_SPLIT


async def expand_idea_stream(
    llm: LLMClient,
    db: AsyncSession,
    project: Project,
    request_text: str | None = None,
    use_reference: bool = False,
) -> AsyncIterator[dict]:
    """扩写灵感为完整剧本。

    SSE 事件序列：
      {"event": "progress", "data": {...阶段...}}
      {"event": "token", "data": "<增量文本>"} ...
      {"event": "done",  "data": {"script_version_id": ..., "version": ..., "length": ...}}
    流结束后把全文存为 script_versions 新版本（版本号自增）。
    若项目有已完成的 script 澄清会话（P4），把已确认的创作要素合并进 user。
    P4.3：对话日志——用户输入在调模型前落库（刷新可见、中途断线也留痕），
    剧本全文随版本一起落库（meta 带 version/length/usage）。
    P4.4：
      - request_text 成为扩写输入并覆盖 project.idea（此前对话框输入从不参与扩写）；
      - use_reference=True 为「修订」：user = 上一版剧本全文 + 已定稿角色锚点 + 修改要求，
        system 换 SYSTEM_EXPAND_REVISE；不走共享前缀体系，无缓存风险；同样产出新版本留痕。
    """
    yield {"event": "progress", "data": {"phase": "connecting", "message": "正在连接模型，剧本扩写通常需要 3-4 分钟"}}

    from app.services.chat_log import add_message
    from app.services.clarify import get_script_answers

    if request_text:
        if not use_reference:
            project.idea = request_text  # 新灵感成为项目当前灵感
        # 用户原话通常已被记过：确认流里记在「待确认」卡之前；P13.3 工具流里记在
        # chat_reply_stream（聊天入口先落库再进工具循环）。两种链路的共同点是
        # 最近一条 user 消息就是这句原话 → 相同即视为重复，不再追加。
        recent = (await db.execute(
            select(ChatMessage.role, ChatMessage.kind, ChatMessage.text)
            .where(ChatMessage.project_id == project.id)
            .order_by(ChatMessage.id.desc()).limit(4)
        )).all()
        duplicate = False
        for role, _kind, text in recent:
            if role == "user":
                duplicate = text == request_text
                break
        if not duplicate:
            await add_message(db, project.id, "user", request_text, commit=True)

    answers = await get_script_answers(db, project)
    answer_block = ""
    if answers:
        lines = ["【创作要素澄清（用户已确认，扩写时必须遵守）】"]
        for item in answers:
            lines.append(f"- {item['q']} → {item['a']}")
        answer_block = "\n\n" + "\n".join(lines)

    system = SYSTEM_EXPAND
    base_version = None
    if use_reference:
        head, base_version = await revise_context(db, project)
        instruction = request_text or "在上一版基础上优化"
        user = f"{head}\n\n【修改要求】\n{instruction}{answer_block}"
        system = SYSTEM_EXPAND_REVISE
    else:
        user = f"{project.idea}{answer_block}"

    def on_attempt(attempt: int) -> None:
        nonlocal progress
        progress = {"phase": "requesting", "attempt": attempt}

    def on_retry(attempt: int, exc: Exception, delay: float) -> None:
        nonlocal progress
        progress = {
            "phase": "retry",
            "attempt": attempt,
            "wait_sec": round(delay, 1),
            "message": f"网关繁忙，{round(delay, 1)}s 后重试（{type(exc).__name__}）",
        }

    def on_first_token(wait: float) -> None:
        nonlocal progress
        progress = {"phase": "streaming", "first_token_sec": round(wait, 1)}

    progress: dict = {"phase": "requesting", "attempt": 1}
    last_reported: dict = {}
    usage: dict = {}
    parts: list[str] = []

    def on_usage(u: dict) -> None:
        nonlocal usage
        usage = u

    async for token in llm.chat_stream(
        system, user,
        on_attempt=on_attempt, on_retry=on_retry, on_first_token=on_first_token,
        on_usage=on_usage,
    ):
        # 状态变化（连接/重试/首 token）插入一条 progress，让前端有感知
        if progress.get("phase") != last_reported.get("phase") or progress.get("attempt") != last_reported.get("attempt"):
            yield {"event": "progress", "data": dict(progress)}
            last_reported = dict(progress)
        parts.append(token)
        yield {"event": "token", "data": token}

    content = "".join(parts)

    last_version = await db.scalar(
        select(ScriptVersion.version)
        .where(ScriptVersion.project_id == project.id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )
    version = (last_version or 0) + 1
    sv = ScriptVersion(project_id=project.id, version=version, content=content)
    db.add(sv)
    # 新剧本落库后回到草稿态（分镜尚未基于本版拆分，不能停在「扩写中」）
    project.status = "draft"
    await add_message(
        db, project.id, "assistant", content, "done",
        {
            "version": version, "length": len(content), "usage": usage or None,
            "mode": "revise" if use_reference else "expand", "base_version": base_version,
        },
    )
    await db.commit()

    # data 直接放 dict，由路由层统一 JSON 编码（服务层 dumps 会造成双重编码，docs/06 坑）
    yield {
        "event": "done",
        "data": {
            "script_version_id": sv.id,
            "version": sv.version,
            "length": len(content),
            "mode": "revise" if use_reference else "expand",
            "base_version": base_version,
            "usage": usage or None,  # 上下文占用与缓存命中（前端画圆环/命中率）
        },
    }


async def split_scenes_stream(
    llm: LLMClient, db: AsyncSession, project: Project
) -> AsyncIterator[dict]:
    """取最新剧本版本 → LLM 拆分 → 覆盖式落 scenes/shots。

    P4 起为 SSE 生成器：progress(requesting/saving) → done(data=旧同步契约同构)。
    重复 split 会清掉旧场景重建（分镜表以最新拆分为准）。
    无剧本版本 → ValueError（路由层预检先行 409，此处兜底）。
    """
    sv = await db.scalar(
        select(ScriptVersion)
        .where(ScriptVersion.project_id == project.id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )
    if sv is None:
        raise ValueError("该项目还没有剧本版本，请先调用 expand")

    yield {
        "event": "progress",
        "data": {"phase": "requesting", "message": "正在拆分场景与分镜（大剧本约 2-3 分钟）"},
    }

    # 所有端点共用同一段稳定前缀（第一条 system），让 split / extract /
    # clarify / char prompt 跨端点复用同一份硬盘缓存；user 只留触发语。
    shared_prefix = await build_shared_prefix(db, project)
    data = await llm.chat_json(
        SYSTEM_SPLIT, "请按上述剧本完成拆分，输出 JSON。", shared_prefix=shared_prefix
    )

    # 清旧数据，重建
    await db.execute(
        delete(Shot).where(
            Shot.scene_id.in_(select(Scene.id).where(Scene.project_id == project.id))
        )
    )
    await db.execute(delete(Scene).where(Scene.project_id == project.id))

    scene_rows: list[dict] = []
    for s in data.get("scenes", []):
        # 场景视觉提示词即本场景的环境锚点串（出图时原样复用、不改写）
        visual_prompt = str(s.get("visual_prompt", ""))
        scene = Scene(
            project_id=project.id,
            seq=int(s.get("seq", len(scene_rows) + 1)),
            title=str(s.get("title", ""))[:128],
            summary=str(s.get("summary", "")),
            visual_prompt=visual_prompt,
        )
        db.add(scene)
        await db.flush()
        for sh in s.get("shots", []):
            image_desc = str(sh.get("image_desc", ""))
            # 铁律：同场景环境描述逐字一致。LLM 偶发漏写环境锚点时在这里兜底前置。
            if visual_prompt and visual_prompt not in image_desc:
                image_desc = f"{visual_prompt}；{image_desc}"
            db.add(
                Shot(
                    scene_id=scene.id,
                    seq=int(sh.get("seq", 1)),
                    image_desc=image_desc,
                    dialogue=str(sh.get("dialogue", "")),
                    emotion=str(sh.get("emotion", ""))[:64],
                    shot_size=str(sh.get("shot_size", ""))[:32],
                    camera_move=str(sh.get("camera_move", ""))[:32],
                    duration_sec=int(sh.get("duration_sec", 4) or 4),
                    transition=str(sh.get("transition", ""))[:32],
                    sfx=str(sh.get("sfx", ""))[:64],
                    # P3：split 顺带产出的英文 tag，出图时原样拼接（零额外 LLM 调用）
                    image_prompt_en=str(sh.get("image_prompt_en", "")),
                    status="pending",
                )
            )
        scene_rows.append(s)

    project.status = "storyboarding"
    await db.commit()

    yield {
        "event": "progress",
        "data": {"phase": "saving", "scene_count": len(scene_rows)},
    }

    # commit 后重取并预加载 shots（异步下不可惰性加载），供响应序列化
    scenes = await get_storyboard(db, project.id)
    # data 直接放 dict，由路由层统一 JSON 编码；结构与旧同步契约完全一致
    shot_count = sum(len(s.shots) for s in scenes)
    yield {
        "event": "done",
        "data": {
            "scenes": [SceneOut.model_validate(s).model_dump(mode="json") for s in scenes],
            "text": f"拆分完成：{len(scenes)} 场景 / {shot_count} 镜",
        },
    }


async def get_storyboard(db: AsyncSession, project_id: int) -> list[Scene]:
    """按序取完整分镜表（场景 + 镜头，显式预加载 shots）。"""
    result = await db.execute(
        select(Scene)
        .where(Scene.project_id == project_id)
        .options(selectinload(Scene.shots))
        .order_by(Scene.seq)
    )
    return list(result.scalars().all())


# ---- P13：工具版「修订上一版」（对话里说「第二场改雨夜」时由助手自己调） ----

async def revise_context(db: AsyncSession, project: Project) -> tuple[str, int]:
    """拼「上一版剧本 + 已定稿角色锚点」的公共前缀，返回 (head, base_version)。

    expand(use_reference=True) 与 revise_script_once 共用，保证两条路径喂给模型的
    上下文逐字一致——否则同一句修改要求会得到两种结果，排查时无从对照。
    """
    prev = await db.scalar(
        select(ScriptVersion)
        .where(ScriptVersion.project_id == project.id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )
    if prev is None:
        raise ValueError("该项目还没有剧本版本，无法引用上一版：先 expand 出一版")
    chars = (
        await db.execute(
            select(Character).where(Character.project_id == project.id).order_by(Character.id)
        )
    ).scalars().all()
    char_lines = [f"- {c.name}：{c.anchor}" for c in chars if c.anchor] or [
        "（暂无角色卡，人物以剧本为准）"
    ]
    head = (
        f"【上一版剧本（v{prev.version}）】\n{prev.content}\n\n"
        "【已定稿角色设定（外貌锚点逐字保留）】\n" + "\n".join(char_lines)
    )
    return head, prev.version


async def revise_script_once(
    llm: LLMClient, db: AsyncSession, project: Project, requirement: str
) -> dict:
    """非流式修订：收集全文后存为新版本，返回给工具层。

    为什么不做流式：工具调用期间前端只有一个 progress 气泡，逐 token 推出去也没有容器接；
    宁可等完一次性返回，也不要一半剧本一半工具消息。
    慢是真的慢（整篇重写 2-4 分钟），所以调用方要在 progress 里说清楚。
    """
    from app.services.chat_log import add_message

    head, base_version = await revise_context(db, project)
    user = f"{head}\n\n【修改要求】\n{requirement}"
    usage: dict = {}
    parts: list[str] = []
    async for token in llm.chat_stream(
        SYSTEM_EXPAND_REVISE, user, on_usage=lambda u: usage.update(u or {})
    ):
        parts.append(token)
    content = "".join(parts).strip()
    if not content:
        raise ValueError("模型返回空内容（网关可能中断），这次没有生成新版本")

    last_version = await db.scalar(
        select(ScriptVersion.version)
        .where(ScriptVersion.project_id == project.id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )
    version = (last_version or 0) + 1
    sv = ScriptVersion(project_id=project.id, version=version, content=content)
    db.add(sv)
    # 新剧本落库后分镜就过期了：状态回到 draft，前端会提示需要重新 split
    project.status = "draft"
    await add_message(
        db, project.id, "assistant", content, "done",
        {
            "version": version, "length": len(content), "usage": usage or None,
            "mode": "revise_tool", "base_version": base_version,
        },
    )
    await db.commit()
    await db.refresh(sv)
    return {
        "script_version_id": sv.id,
        "version": version,
        "base_version": base_version,
        "length": len(content),
        "chars": len(content),
        "stale_storyboard": True,
        "note": "新版本已存；分镜还是上一版剧本拆的，需要重新 split 才能对上",
    }
