"""P7：联网检索服务（与对话模型解耦）。

设计成适配器：`search_kind` 决定走哪个供应商，换 GLM / 其他模型只加一个分支，
chat 工具层完全不动。目前内置：
  - `deepseek_tools`：`POST {base}/tools/search`、`/tools/fetch`（DeepSeek 官方）
  - `off`：显式关闭
  - `auto`：base_url 含 deepseek 才启用 deepseek_tools，否则 off（不会拿错接口去试）

为什么不用模型自带的 `deepseek_web_search` 服务端工具：那条路由由模型决定要不要搜，
我们拿不到检索词、来源和条数；Search/Fetch 是原始 JSON API，可控、可审计、可展示来源。
鉴权与对话模型默认共用同一个 Key，也可以单独配 `search_base_url` / `search_api_key`。
"""
from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.services import llm_settings

_SEARCH_MAX = 10
_CONTENT_LIMIT = 6000


def _resolve(cfg: dict) -> tuple[str, str, str]:
    """返回 (适配器名, base_url, api_key)；search_* 留空时回退到对话模型配置。"""
    kind = str(cfg.get("search_kind") or "auto").strip()
    base = str(cfg.get("search_base_url") or cfg.get("base_url") or "").rstrip("/")
    key = str(cfg.get("search_api_key") or cfg.get("api_key") or "")
    if kind == "auto":
        kind = "deepseek_tools" if "deepseek" in base.lower() else "off"
    if kind == "off":
        raise ValueError(
            "当前对话模型没有配置联网检索：到「设置 → 模型」把检索方式设为 deepseek_tools，"
            "或接入对应供应商的适配器"
        )
    if not base or not key:
        raise ValueError("联网检索缺少接口地址或 API Key，请到「设置 → 模型」补全")
    if kind == "deepseek_tools" and urlparse(base).path in ("", "/"):
        # DeepSeek 对话 base 常填 https://api.deepseek.com（不带 /v1），
        # 但 Search/Fetch 的正式路径是 /v1/tools/*，这里补齐
        base = base + "/v1"
    return kind, base, key


async def _cfg(db: AsyncSession) -> dict:
    stored = await llm_settings.get_stored_llm_config(db)
    cfg, _ = llm_settings.resolve_llm_config(stored)
    return cfg


def _client() -> httpx.AsyncClient:
    # 本机网关/代理时 trust_env 会把请求交给系统代理，这里与 LLMClient 同样处理
    return httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=90.0), trust_env=True)


async def search(db: AsyncSession, query: str, count: int = 5, need_content: bool = False) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        raise ValueError("query 不能为空")
    kind, base, key = _resolve(await _cfg(db))
    if kind != "deepseek_tools":
        raise ValueError(f"暂未实现检索适配器：{kind}")
    n = max(1, min(int(count or 5), _SEARCH_MAX))
    payload = {"query": query, "count": n, "need_content": bool(need_content)}
    async with _client() as client:
        resp = await client.post(
            f"{base}/tools/search", json=payload, headers={"Authorization": f"Bearer {key}"}
        )
    if resp.status_code == 404:
        raise ValueError("当前检索接口返回 404：确认 base_url 指向支持 /tools/search 的服务")
    if resp.status_code >= 400:
        raise ValueError(f"检索失败 HTTP {resp.status_code}：{resp.text[:200]}")
    data = resp.json()
    results = []
    for item in (data.get("results") or [])[:n]:
        row = {
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "summary": (item.get("summary") or item.get("snippet") or "")[:1200],
            "site": item.get("site_name"),
            "date": item.get("date"),
            "authority": item.get("authority"),
        }
        if need_content and item.get("content"):
            row["content"] = str(item["content"])[:_CONTENT_LIMIT]
        results.append(row)
    return {"query": query, "provider": kind, "count": len(results), "results": results}


async def fetch(db: AsyncSession, url: str) -> dict[str, Any]:
    url = (url or "").strip()
    host = (urlparse(url).hostname or "").lower()
    if not host:
        raise ValueError("url 不合法")
    kind, base, key = _resolve(await _cfg(db))
    if kind != "deepseek_tools":
        raise ValueError(f"暂未实现抓取适配器：{kind}")
    async with _client() as client:
        resp = await client.post(
            f"{base}/tools/fetch", json={"url": url}, headers={"Authorization": f"Bearer {key}"}
        )
    if resp.status_code == 404:
        raise ValueError("当前检索接口返回 404：确认 base_url 指向支持 /tools/fetch 的服务")
    if resp.status_code >= 400:
        raise ValueError(f"抓取失败 HTTP {resp.status_code}：{resp.text[:200]}")
    data = resp.json()
    text = data.get("content") or data.get("markdown") or data.get("text") or ""
    return {
        "url": data.get("url") or url,
        "title": data.get("title") or "",
        "content": str(text)[:_CONTENT_LIMIT],
        "truncated": len(str(text)) > _CONTENT_LIMIT,
        "provider": kind,
    }

