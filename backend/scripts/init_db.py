"""一次性初始化脚本：创建 script_assistant 库（utf8mb4）并按 tables.py 建表。全异步。

运行：uv run python scripts/init_db.py
"""
import asyncio
import sys
from pathlib import Path
from urllib.parse import urlparse, unquote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import settings
from app.database import engine
from app.models.tables import Base  # noqa: F401


async def main() -> None:
    # 1) 连服务器（不带库名）建库
    parsed = urlparse(settings.database_url)
    db_name = parsed.path.lstrip("/").split("?")[0]
    server_url = settings.database_url.replace(f"/{db_name}", "/", 1)
    engine_server = create_async_engine(server_url, pool_pre_ping=True)
    async with engine_server.begin() as conn:
        await conn.execute(
            text(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        )
    await engine_server.dispose()
    print(f"数据库 {db_name} 就绪")

    # 2) 建表
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()
    print("全部表已创建（create_all）")


asyncio.run(main())
