"""补齐缺 portrait 的角色（P13）。

背景：IP-Adapter 锁脸只认**单人正面像**；三视图拼贴稿是白底多视角，拿去当参考会把画面
洗白、长出竖条（P8 实测）。项目 1 有 5 个角色只有三视图定稿稿，锁脸因此只覆盖了 2/7。

用法（ComfyUI 要先起来）：
    cd backend && uv run python scripts/gen_portraits.py 1          # 项目 1 全部缺的
    cd backend && uv run python scripts/gen_portraits.py 1 --limit 1 # 先试一个
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app.comfy.client import ComfyClient  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.models.tables import Character, Project  # noqa: E402
from app.services import image_service  # noqa: E402


async def main(
    project_id: int, limit: int | None, seed: int | None, ids: list[int] | None, force: bool
) -> int:
    async with SessionLocal() as db:
        project = await db.get(Project, project_id)
        if project is None:
            print(f"项目 {project_id} 不存在")
            return 1
        stmt = select(Character).where(Character.project_id == project_id)
        if ids:
            stmt = stmt.where(Character.id.in_(ids))
        elif not force:
            stmt = stmt.where(Character.portrait_asset_id.is_(None))
        chars = (await db.execute(stmt.order_by(Character.id))).scalars().all()
        todo = [c for c in chars if (c.appearance_prompt or "").strip()]
        print(f"项目 {project.name}：命中 {len(chars)} 个，可生成 {len(todo)} 个", flush=True)
        if limit:
            todo = todo[:limit]

        comfy = ComfyClient()
        try:
            ok = 0
            for c in todo:
                print(f"[{c.id}] {c.name} …", flush=True)
                try:
                    result = await image_service.generate_character(
                        db, comfy, c, project, portrait=True, seed=seed
                    )
                    ok += 1
                    print(
                        f"  ok asset={result['asset'].id} template={result['template']} "
                        f"seed={result['seed']}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 - 单个失败不拖垮整批
                    print(f"  fail {type(exc).__name__}: {exc}", flush=True)
            print(f"完成：成功 {ok}/{len(todo)}", flush=True)
            return 0 if ok == len(todo) else 2
        finally:
            await comfy.aclose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project_id", type=int)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ids", type=str, default="", help="逗号分隔的角色 id，只重出这几个")
    ap.add_argument("--force", action="store_true", help="已有 portrait 也重出")
    args = ap.parse_args()
    id_list = [int(x) for x in args.ids.split(",") if x.strip().isdigit()] or None
    raise SystemExit(
        asyncio.run(main(args.project_id, args.limit, args.seed, id_list, args.force))
    )
