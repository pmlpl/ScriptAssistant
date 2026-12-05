"""出关验收：走一次真实对话链路，让模型自己决定调什么工具。

只跑 1 轮对话（真实 LLM，deepseek-flash），把模型选的工具、参数、工具返回、最终回答
全部打印出来。用途：验证「助手」本身，而不是「脚本代跑」。

    cd backend && uv run python scripts/probe_agent.py 1 "给外婆出一张 portrait"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.comfy.client import ComfyClient  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.models.tables import Project  # noqa: E402
from app.services import chat_service, llm_settings  # noqa: E402


async def main(project_id: int, text: str) -> int:
    async with SessionLocal() as db:
        project = await db.get(Project, project_id)
        if project is None:
            print(f"项目 {project_id} 不存在")
            return 1
        stored = await llm_settings.get_stored_llm_config(db)
        cfg, source = llm_settings.resolve_llm_config(stored)
        llm = llm_settings.build_llm_client(cfg)
        if llm is None:
            print("LLM 未配置")
            return 1
        print(f"模型={cfg.get('model')} 来源={source}")
        print(f"提问：{text}\n" + "=" * 60, flush=True)

        comfy = ComfyClient()
        t0 = time.time()
        answer: list[str] = []

        # 记录模型自己发起的每一次工具调用（chat_service 里 execute_tool 是直接导入的，
        # 所以要打在 chat_service 上，不是 chat_tools 上）
        original = chat_service.execute_tool

        async def spy(db_, project_, name, arguments, **kwargs):
            print(f"[call] {name} {arguments}", flush=True)
            return await original(db_, project_, name, arguments, **kwargs)

        chat_service.execute_tool = spy
        try:
            async for event in chat_service.chat_reply_stream(
                llm, db, project, text, comfy=comfy, forge=None
            ):
                kind = event.get("event")
                data = event.get("data")
                if kind == "progress":
                    print(f"[progress] {data}", flush=True)
                elif kind == "tool":
                    print(f"[tool] {data}", flush=True)
                elif kind == "image":
                    print(f"[image] {data.get('label') or data}", flush=True)
                elif kind == "token":
                    answer.append(str(data))
                elif kind == "done":
                    print("\n[done]", json.dumps(data, ensure_ascii=False)[:1500], flush=True)
        finally:
            await comfy.aclose()
            if hasattr(llm, "aclose"):
                await llm.aclose()
        print("=" * 60)
        print(f"耗时 {time.time() - t0:.1f}s")
        print("最终回答：\n" + "".join(answer))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project_id", type=int)
    ap.add_argument("text")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.project_id, args.text)))
