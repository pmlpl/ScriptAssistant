"""P2 角色链路（前半）：从剧本提取角色 + 生成形象提示词。全异步。

画像/锚点串/立绘三段式提示词的口径见 llm_client.py 的 SYSTEM_* 常量；
数据落 characters 表（docs/02）。澄清状态机在 services/clarify.py。
"""
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.tables import Character, Project, ScriptVersion
from app.services.context_prefix import build_shared_prefix
from app.services.llm_client import (
    LLMClient,
    SYSTEM_CHAR_PROMPT,
    SYSTEM_EXTRACT_CHARS,
)


async def extract_characters(
    llm: LLMClient, db: AsyncSession, project: Project
) -> list[Character]:
    """取最新剧本 → LLM 提取角色 → 覆盖式落 characters 表。

    重复提取会清掉旧角色重建（与 split 一致的语义）。
    项目无剧本版本时抛 ValueError（路由映射 409）。
    """
    sv = await db.scalar(
        select(ScriptVersion)
        .where(ScriptVersion.project_id == project.id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )
    if sv is None:
        raise ValueError("该项目还没有剧本版本，请先调用 expand")

    # 与 split / clarify / char prompt 共用同一稳定前缀（缓存命中）；user 只留触发语
    shared_prefix = await build_shared_prefix(db, project)
    data = await llm.chat_json(
        SYSTEM_EXTRACT_CHARS,
        "请按上述剧本提取全部角色，输出 JSON。",
        shared_prefix=shared_prefix,
    )
    await db.execute(delete(Character).where(Character.project_id == project.id))

    characters: list[Character] = []
    for c in data.get("characters", []):
        char = Character(
            project_id=project.id,
            name=str(c.get("name", ""))[:64],
            bio=str(c.get("bio", "")),
            anchor=str(c.get("anchor", "")),
            props=c.get("props") or [],
        )
        db.add(char)
        characters.append(char)
    await db.commit()
    return characters


async def get_characters(db: AsyncSession, project_id: int) -> list[Character]:
    result = await db.execute(
        select(Character).where(Character.project_id == project_id).order_by(Character.id)
    )
    return list(result.scalars().all())


async def build_character_prompt(
    llm: LLMClient, db: AsyncSession, project: Project, character: Character
) -> dict:
    """生成/更新角色形象提示词：锚点串 + 立绘描述 + 英文关键词 + 负面词。

    画风锚点串统一放在 shared_prefix（context_prefix.build_shared_prefix），
    由 LLM 原样融入；锚点串一旦产出即视为不可变，后续分镜原样复用。
    变化内容只放 user，避免缓存前缀分叉。
    """
    user = (
        f"角色名：{character.name}\n"
        f"人物小传：{character.bio}\n"
        f"已有锚点串：{character.anchor or '（待生成）'}\n"
        f"随身道具：{character.props or []}\n"
        "项目画风锚点串见前缀，须原样融入 prompt，不得改写。\n"
    )
    shared_prefix = await build_shared_prefix(db, project)
    data = await llm.chat_json(SYSTEM_CHAR_PROMPT, user, shared_prefix=shared_prefix)

    anchor = str(data.get("anchor", "")) or character.anchor
    prompt = str(data.get("prompt", ""))
    english = str(data.get("english", ""))
    appearance = prompt if prompt else character.appearance_prompt
    if english:
        appearance = f"{appearance}\n{english}" if appearance else english
    negative = str(data.get("negative", ""))

    character.anchor = anchor
    character.appearance_prompt = appearance
    character.negative_prompt = negative
    await db.commit()
    return {"appearance_prompt": appearance, "negative": negative}
