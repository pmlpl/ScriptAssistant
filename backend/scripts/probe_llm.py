"""LLM 连通性探测：非流式 x3 + 流式 x1，只打印到终端不落盘。

配置一律读 backend/.env（LLM_BASE_URL / LLM_API_KEY / LLM_MODEL），不硬编码地址或密钥。
运行：uv run python scripts/probe_llm.py
"""
import asyncio
import sys
import time
from pathlib import Path

from dotenv import dotenv_values
from openai import AsyncOpenAI, OpenAI

sys.stdout.reconfigure(encoding="utf-8")
ENV = dotenv_values(Path(__file__).resolve().parent.parent / ".env")
BASE_URL = ENV.get("LLM_BASE_URL", "")
KEY = ENV.get("LLM_API_KEY", "")
MODEL = ENV.get("LLM_MODEL", "")


def usage_line(usage) -> str:
    if usage is None:
        return "usage=None"
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    miss = getattr(usage, "prompt_cache_miss_tokens", None)
    return (
        f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
        f"cache_hit={hit} cache_miss={miss}"
    )


def probe_sync() -> list[str]:
    lines: list[str] = []
    c = OpenAI(base_url=BASE_URL, api_key=KEY, timeout=60)
    for i in range(3):
        t = time.time()
        try:
            r = c.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": "只回复两个字：可用"}],
                max_tokens=64,  # thinking 模型会吃掉 token，别设太小导致 content 为空
            )
            lines.append(
                f"第{i+1}次 非流式 OK {time.time()-t:.1f}s "
                f"content={r.choices[0].message.content!r} | {usage_line(r.usage)}"
            )
        except Exception as e:
            lines.append(f"第{i+1}次 非流式 ERR {time.time()-t:.1f}s {type(e).__name__}: {str(e)[:150]}")
    return lines


async def probe_stream() -> list[str]:
    lines: list[str] = []
    c = AsyncOpenAI(base_url=BASE_URL, api_key=KEY, timeout=60)
    t = time.time()
    try:
        stream = await c.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "写一句10字以内的句子"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = 0
        usage = None
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            d = chunk.choices[0].delta.content if chunk.choices else None
            if d:
                chunks += 1
        lines.append(f"流式 OK {time.time()-t:.1f}s chunks={chunks} | {usage_line(usage)}")
    except Exception as e:
        lines.append(f"流式 ERR {time.time()-t:.1f}s {type(e).__name__}: {str(e)[:150]}")
    return lines


async def main() -> None:
    if not (BASE_URL and KEY and MODEL):
        print("探测失败：backend/.env 缺 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL")
        return
    lines = [f"base_url={BASE_URL}", f"model={MODEL}", "（密钥已隐藏）"]
    lines += probe_sync()
    lines += await probe_stream()
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
