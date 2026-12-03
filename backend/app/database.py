"""数据库引擎与会话（全异步）。建库（CREATE DATABASE）由 scripts/init_db.py 负责。"""
from collections.abc import AsyncGenerator

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import settings

engine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_recycle=3600,
)
# expire_on_commit=False：提交后 ORM 对象属性仍可直接读，避免异步上下文里
# 触发同步惰性刷新而抛 MissingGreenlet
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        yield session


# P2 表扩展的幂等迁移：create_all 不会给已存在的表加列，这里按缺失列补 ALTER。
# 测试库走 create_all 已是新结构，defs 为空时直接跳过。
_P2_COLUMNS: dict[str, dict[str, str]] = {
    "scenes": {"visual_prompt": "TEXT"},
    "shots": {
        "shot_size": "VARCHAR(32)",
        "camera_move": "VARCHAR(32)",
        "duration_sec": "INTEGER DEFAULT 4",
        "transition": "VARCHAR(32)",
        "sfx": "VARCHAR(64)",
    },
    "characters": {
        "anchor": "TEXT",
        "props": "JSON",
        "negative_prompt": "TEXT",
    },
}


async def ensure_p2_columns() -> None:
    """服务启动时补齐 P2 新增列（MySQL 旧库场景），幂等。"""
    await _ensure_columns(_P2_COLUMNS)


# P3 出图闭环的列扩展：shots 加英文出图 tag，assets 加复现信息。
_P3_COLUMNS: dict[str, dict[str, str]] = {
    "shots": {"image_prompt_en": "TEXT"},
    "assets": {
        "negative_prompt": "TEXT",
        "template_name": "VARCHAR(64)",
        "meta": "JSON",
    },
}


async def ensure_p3_columns() -> None:
    """服务启动时补齐 P3 新增列（MySQL 旧库场景），幂等。"""
    await _ensure_columns(_P3_COLUMNS)


async def _ensure_columns(defs: dict[str, dict[str, str]]) -> None:
    async with engine.begin() as conn:
        existing = {
            table: {col["name"] for col in await conn.run_sync(
                lambda sync_conn, t=table: inspect(sync_conn).get_columns(t)
            )}
            for table in defs
        }
        for table, cols in defs.items():
            for name, ddl in cols.items():
                if name not in existing[table]:
                    await conn.execute(
                        text(f"ALTER TABLE `{table}` ADD COLUMN `{name}` {ddl}")
                    )
