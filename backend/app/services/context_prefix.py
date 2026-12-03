"""项目级共享上下文前缀（DeepSeek 硬盘缓存优化）。全异步。

DeepSeek 缓存从第 0 个 token 算前缀，只有完整相同的前缀才能命中。
把「最新剧本全文 + 项目画风锚点串」作为所有 LLM 端点共用的第一条 system 消息，
让 split / extract / clarify / char prompt 跨端点复用同一段长前缀。

约定：本函数输出必须与调用方无关（不能掺入角色名、qa、任务指令等变化内容），
否则前缀分叉、命中率归零。
"""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.tables import Project, ScriptVersion

STYLE_PLACEHOLDER = "（未设定画风）"


def style_anchor(project: Project) -> str:
    """画风锚点串。键名兼容 `style_anchor`（P2.4 起口径）与早期 `style_suffix`。
    prompt_factory 出图时也复用本函数，保证 LLM 前缀与出图后缀是同一串。"""
    style = project.style_config or {}
    if isinstance(style, dict):
        return style.get("style_anchor") or style.get("style_suffix") or STYLE_PLACEHOLDER
    return str(style) if style else STYLE_PLACEHOLDER


_style_anchor = style_anchor  # 旧名保留


async def build_shared_prefix(db: AsyncSession, project: Project) -> str:
    """构造所有端点共用的稳定前缀；没有剧本版本时退化为仅画风（保证可调用）。"""
    sv = await db.scalar(
        select(ScriptVersion)
        .where(ScriptVersion.project_id == project.id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )
    script = sv.content if sv is not None else "（该项目尚无剧本版本）"
    return (
        "【项目剧本全文】\n"
        f"{script}\n\n"
        "【项目画风锚点串（原样复用，不得改写）】\n"
        f"{style_anchor(project)}"
    )
