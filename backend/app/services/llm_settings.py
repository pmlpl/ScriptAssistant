"""全局 LLM 配置（P4.5）：app_settings 单行 key='llm'，缺失字段走 .env 兜底。

保存后由路由即时重建 app.state.llm，无需重启；API Key 只落库、不回显。
"""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.tables import AppSetting
from app.services.llm_client import LLMClient

SETTINGS_KEY = "llm"
DEFAULT_CONTEXT_WINDOW = 1_000_000


def env_llm_config() -> dict:
    """当前 .env 的兜底配置。"""
    return {
        "base_url": settings.llm_base_url,
        "api_key": settings.llm_api_key,
        "model": settings.llm_model,
        "context_window": settings.llm_context_window,
        "search_kind": settings.search_kind,
        "search_base_url": settings.search_base_url,
        "search_api_key": settings.search_api_key,
    }


async def get_stored_llm_config(db: AsyncSession) -> dict | None:
    """读取已保存的配置；没有记录返回 None（表示全走 .env）。"""
    row = await db.scalar(select(AppSetting).where(AppSetting.key == SETTINGS_KEY))
    if row is None or not isinstance(row.value, dict):
        return None
    return dict(row.value)


def resolve_llm_config(stored: dict | None) -> tuple[dict, str]:
    """合并 .env 与已保存配置，返回 (生效配置, 来源 env|db)。"""
    env = env_llm_config()
    if not stored:
        return env, "env"
    return {**env, **stored}, "db"


async def save_llm_config(db: AsyncSession, patch: dict) -> dict:
    """只把显式传入的字段写入 JSON；未传字段继续由 .env / 既有值兜底。"""
    stored = await get_stored_llm_config(db) or {}
    merged = {**stored, **patch}
    row = await db.scalar(select(AppSetting).where(AppSetting.key == SETTINGS_KEY))
    if row is None:
        db.add(AppSetting(key=SETTINGS_KEY, value=merged))
    else:
        # 赋新 dict（不原地改 JSON 列，避免 SQLAlchemy 判等吞 UPDATE，见 docs/06）
        row.value = merged
    await db.commit()
    return merged


def build_llm_client(cfg: dict) -> LLMClient | None:
    """无 Key 时不构造客户端（依赖注入层会返回 503）。"""
    if not cfg.get("api_key"):
        return None
    return LLMClient(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        model=cfg["model"],
    )


def public_llm_config(cfg: dict, source: str) -> dict:
    """对外安全视图：不回显 API Key，只给是否已配置。"""
    return {
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "context_window": int(cfg.get("context_window") or DEFAULT_CONTEXT_WINDOW),
        "api_key_set": bool(cfg.get("api_key")),
        "source": source,
        "search_kind": cfg.get("search_kind") or "auto",
        "search_base_url": cfg.get("search_base_url") or cfg.get("base_url") or "",
        "search_api_key_set": bool(cfg.get("search_api_key") or cfg.get("api_key")),
    }
