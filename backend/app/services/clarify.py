"""P2 澄清状态机（第一条 agent 回路）。全异步。

控制流归 agent：LLM 判断信息是否足够，不够就产出问题，够了就落结果。
harness 只做三件事：持久化 ClarifySession、把问题发成 SSE 事件、把结果落表。

P4 起三个 topic 全部实装：
  script        剧本级创作要素澄清 → done 后 qa 落库，expand 时合并进 user
  character:{id} 角色画像澄清 → done 后画像落 characters 表
  shot:{id}      镜头画面澄清 → done 后顺带产出新 image_prompt_en 覆盖落库（零额外调用，
                 与 P3「split 顺带产英文」同一设计哲学）

SSE 事件序列：progress（请求中）→ question* / done；data 为 dict，由路由层统一 JSON 编码。
"""
from collections.abc import AsyncIterator
from copy import deepcopy
from datetime import datetime
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.tables import Character, ClarifySession, Project, Scene, Shot
from app.services.context_prefix import build_shared_prefix
from app.services.llm_client import LLMClient, SYSTEM_CLARIFY_CHAR


async def _get_or_create_session(
    db: AsyncSession, project: Project, topic: str
) -> ClarifySession:
    """同 project+topic 复用未结束的会话；没有则新建。"""
    session = await db.scalar(
        select(ClarifySession)
        .where(
            ClarifySession.project_id == project.id,
            ClarifySession.topic == topic,
            ClarifySession.status == "open",
        )
        .order_by(ClarifySession.id.desc())
        .limit(1)
    )
    if session is None:
        session = ClarifySession(
            project_id=project.id, topic=topic, qa=[], status="open"
        )
        db.add(session)
        await db.flush()
    return session


async def _load_topic_target(
    db: AsyncSession, project: Project, topic: str
) -> tuple[Character | None, Shot | None]:
    """按 topic 取目标实体并校验归属；不属于该项目 → ValueError → 路由层 error 事件。"""
    character = shot = None
    if topic.startswith("character:"):
        char_id = int(topic.split(":", 1)[1])
        character = await db.get(Character, char_id)
        if character is None or character.project_id != project.id:
            raise ValueError(f"character {char_id} not found in this project")
    elif topic.startswith("shot:"):
        shot_id = int(topic.split(":", 1)[1])
        row = (
            await db.execute(
                select(Shot, Scene.project_id)
                .join(Scene, Shot.scene_id == Scene.id)
                .where(Shot.id == shot_id)
            )
        ).first()
        if row is None or row[1] != project.id:
            raise ValueError(f"shot {shot_id} not found in this project")
        shot = row[0]
    elif topic != "script":
        raise ValueError(f"unknown clarify topic: {topic}")
    return character, shot


def _context_for_topic(
    session: ClarifySession,
    project: Project,
    character: Character | None,
    shot: Shot | None,
) -> str:
    parts = [f"澄清主题：{session.topic}"]
    if character is not None:
        parts += [
            f"角色名：{character.name}",
            f"已有小传：{character.bio}",
            f"已有锚点串：{character.anchor or '（待生成）'}",
        ]
    elif shot is not None:
        parts += [
            f"镜头画面描述：{shot.image_desc}",
            f"台词：{shot.dialogue or '（无）'}",
            f"情绪：{shot.emotion or '（无）'}",
            f"当前英文出图 tag：{shot.image_prompt_en or '（空）'}",
        ]
    else:  # script：原始灵感就是全部上下文
        parts.append(f"原始灵感：{project.idea}")
    qa = session.qa or []
    if qa:
        lines = ["已有问答（勿重复提问）："]
        for item in qa:
            lines.append(f"  Q: {item.get('q', '')}")
            if item.get("a"):
                lines.append(f"  A: {item['a']}")
        parts.append("\n".join(lines))
    else:
        parts.append("尚无问答，请从最影响结果的信息开始提问。")
    return "\n".join(parts)


def _apply_profile(character: Character, profile: dict) -> None:
    """把 agent 产出的画像落到角色卡；锚点串原样复用不改写。"""
    if profile.get("anchor"):
        character.anchor = str(profile["anchor"])
    if profile.get("detail"):
        character.bio = str(profile["detail"])
    prompt = str(profile.get("prompt", ""))
    english = str(profile.get("english", ""))
    if prompt or english:
        character.appearance_prompt = (
            f"{prompt}\n{english}" if prompt and english else (prompt or english)
        )
    if profile.get("negative"):
        character.negative_prompt = str(profile["negative"])


async def get_script_answers(db: AsyncSession, project: Project) -> list[dict]:
    """取最近一次 script 澄清会话的问答（done 状态），供 expand 合并进 user。"""
    session = await db.scalar(
        select(ClarifySession)
        .where(
            ClarifySession.project_id == project.id,
            ClarifySession.topic == "script",
            ClarifySession.status == "done",
        )
        .order_by(ClarifySession.id.desc())
        .limit(1)
    )
    if session is None:
        return []
    return [i for i in (session.qa or []) if i.get("q") and i.get("a")]


def _script_answers_block(answers: list[dict]) -> str:
    lines = ["【创作要素澄清（用户已确认，扩写时必须遵守）】"]
    for item in answers:
        lines.append(f"- {item['q']} → {item['a']}")
    return "\n".join(lines)


async def clarify_stream(
    llm: LLMClient,
    db: AsyncSession,
    project: Project,
    topic: str,
    answer: str | None,
) -> AsyncIterator[dict]:
    """澄清回路：progress → question* / done。每次调用处理一轮（一个问题 + 一个回答）。

    P4.3 对话日志：用户回答 / agent 提问 / 落库结果 三类定型消息写 chat_messages
    （meta 带 topic + label，刷新后前端据此恢复「待回答」状态）；progress 瞬态不落库。
    """
    from app.services.chat_log import add_message

    character, shot = await _load_topic_target(db, project, topic)
    session = await _get_or_create_session(db, project, topic)
    label = (
        character.name if character is not None
        else f"镜头 {shot.id}" if shot is not None
        else "创作要素"
    )

    # 吸收本轮回答。
    # 必须 deepcopy：浅拷贝时元素 dict 与库里同一对象，原地填充 a 后新旧 list 相等，
    # SQLAlchemy 会认为 JSON 列没变化 → UPDATE 被吞（answer 永远落不了库）。
    qa = deepcopy(session.qa or [])
    if answer:
        # 找到最后一条未回答的问题填上
        for item in reversed(qa):
            if not item.get("a"):
                item["a"] = answer
                item["answered_at"] = datetime.now().isoformat(timespec="seconds")
                break
        else:
            qa.append({"q": "(用户主动补充)", "a": answer,
                       "answered_at": datetime.now().isoformat(timespec="seconds")})
        session.qa = qa
        await add_message(db, project.id, "user", answer, commit=True)

    yield {"event": "progress", "data": {"phase": "requesting",
                                         "message": "设定师正在思考是否需要追问…"}}

    # 剧本全文 / 画风锚点串走统一稳定前缀（跨端点复用缓存）；
    # 角色资料/镜头信息/问答属变化内容，只放 user，绝不掺入前缀。
    shared_prefix = await build_shared_prefix(db, project)
    data = await llm.chat_json(
        SYSTEM_CLARIFY_CHAR,
        _context_for_topic(session, project, character, shot),
        shared_prefix=shared_prefix,
    )
    questions = data.get("questions") or []
    profile = data.get("profile")
    image_prompt_en = str(data.get("image_prompt_en") or "")

    # agent 判定信息足够的信号：character 给画像；script/shot 不再追问即结束
    is_done = bool(profile) or (
        not questions and (topic == "script" or topic.startswith("shot:"))
    )
    if is_done:
        if profile and character is not None:
            _apply_profile(character, profile)
        if image_prompt_en and shot is not None:
            shot.image_prompt_en = image_prompt_en  # 画面澄清结果覆盖英文 tag（原样）
        session.qa = qa
        session.status = "done"
        done_text = (
            f"{label} 画像已落库" if character is not None
            else "镜头画面已更新（新英文 tag 落库）" if shot is not None
            else "创作要素已确认"
        )
        await add_message(
            db, project.id, "assistant", done_text, "done", {"topic": topic, "label": label}
        )
        await db.commit()
        yield {
            "event": "done",
            "data": {
                "session_id": session.id,
                "topic": topic,
                "label": label,
                "status": "done",
                "character_id": character.id if character else None,
                "shot_id": shot.id if shot else None,
                "image_prompt_en": image_prompt_en if shot else None,
                "text": done_text,
            },
        }
        return

    # agent 判断信息不足 → 下一个问题（每轮一个），挂起等回答
    q = str(questions[0]) if questions else "请补充更多细节"
    qa.append({"q": q, "a": "", "answered_at": ""})
    session.qa = qa
    session.status = "open"
    await add_message(db, project.id, "assistant", q, "ask", {"topic": topic, "label": label})
    await db.commit()
    yield {
        "event": "question",
        "data": {"session_id": session.id, "topic": topic, "label": label, "question": q},
    }
