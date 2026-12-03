"""模型下载：HuggingFace（默认走 hf-mirror 镜像）断点续传 + 进度回调；Civitai 需 token。

自己用 httpx Range 实现而不是引 huggingface_hub：要的就是「进度可见 + 断点续传」两件事，
不值得为此拖进一整套 HF 依赖树。约定：
  - 远端请求走系统代理（国内到 hf-mirror 的可达路径），本机 ComfyUI 不走。
  - 半成品落 `<file>.part`，续传从 .part 现有长度发 Range。
  - 下载完成后按 API 给的 size 校验，不一致直接报错（宁可重下）。
"""
from __future__ import annotations

import fnmatch
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from app.config import settings

ProgressCb = Callable[[int, int, str], Awaitable[None]]  # (已下载字节, 总字节, 当前文件)

CIVITAI_API = "https://civitai.com/api/download/models"


class DownloadError(Exception):
    """下载失败（网络 / 404 / 校验不符）。"""


class NeedsToken(DownloadError):
    """Civitai 资源需要登录 token。"""


class Downloader:
    def __init__(
        self,
        hf_endpoint: str | None = None,
        civitai_token: str | None = None,
        client: httpx.AsyncClient | None = None,
        chunk_size: int = 1024 * 1024,
    ) -> None:
        self.hf_endpoint = (hf_endpoint or settings.hf_endpoint).rstrip("/")
        self.civitai_token = civitai_token if civitai_token is not None else settings.civitai_token
        self.chunk_size = chunk_size
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True, trust_env=True
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---- HuggingFace ----
    async def hf_files(self, repo: str) -> list[tuple[str, int]]:
        """列仓库文件 (path, size)。"""
        resp = await self._client.get(f"{self.hf_endpoint}/api/models/{repo}", params={"blobs": "true"})
        if resp.status_code == 404:
            raise DownloadError(f"HF 仓库不存在或为 gated（镜像返回 404）：{repo}")
        if resp.status_code >= 400:
            raise DownloadError(f"HF 列文件失败 {resp.status_code}：{resp.text[:200]}")
        data = resp.json()
        return [
            (s["rfilename"], int(s.get("size") or 0))
            for s in data.get("siblings", [])
            if s.get("rfilename")
        ]

    @staticmethod
    def filter_files(files: list[tuple[str, int]], ignore_prefixes: tuple[str, ...]) -> list[tuple[str, int]]:
        out = []
        for path, size in files:
            if any(fnmatch.fnmatch(path, pat) or path.startswith(pat) for pat in ignore_prefixes):
                continue
            out.append((path, size))
        return out

    async def download_repo(
        self,
        repo: str,
        target_dir: Path,
        ignore_prefixes: tuple[str, ...] = (),
        on_progress: ProgressCb | None = None,
    ) -> list[Path]:
        files = self.filter_files(await self.hf_files(repo), ignore_prefixes)
        if not files:
            raise DownloadError(f"{repo} 过滤后没有可下载文件")
        total = sum(sz for _, sz in files)
        done_bytes = 0
        done_files: list[Path] = []
        for path, size in files:
            dest = target_dir / path
            if dest.exists() and size and dest.stat().st_size == size:
                done_bytes += size
                done_files.append(dest)
                if on_progress:
                    await on_progress(done_bytes, total, path)
                continue
            url = f"{self.hf_endpoint}/{repo}/resolve/main/{path}"
            await self.fetch(url, dest, expected_size=size or None, on_progress=on_progress,
                             base_done=done_bytes, total=total, label=path)
            done_bytes += size
            done_files.append(dest)
        return done_files

    # ---- Civitai ----
    async def download_civitai(
        self, civitai_id: str, dest: Path, on_progress: ProgressCb | None = None
    ) -> Path:
        headers = {"Authorization": f"Bearer {self.civitai_token}"} if self.civitai_token else {}
        try:
            return await self.fetch(f"{CIVITAI_API}/{civitai_id}", dest, headers=headers, on_progress=on_progress)
        except DownloadError as exc:
            if "401" in str(exc) or "403" in str(exc):
                raise NeedsToken(f"Civitai 资源 {civitai_id} 需要登录：请提供 CIVITAI_TOKEN 写入 .env") from exc
            raise

    # ---- 通用断点续传 ----
    async def fetch(
        self,
        url: str,
        dest: Path,
        *,
        headers: dict[str, str] | None = None,
        expected_size: int | None = None,
        on_progress: ProgressCb | None = None,
        base_done: int = 0,
        total: int = 0,
        label: str = "",
    ) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        start = part.stat().st_size if part.exists() else 0
        req_headers = dict(headers or {})
        if start:
            req_headers["Range"] = f"bytes={start}-"
        try:
            async with self._client.stream("GET", url, headers=req_headers) as resp:
                if resp.status_code in (401, 403):
                    raise DownloadError(f"HTTP {resp.status_code}（需授权）{url}")
                if resp.status_code >= 400:
                    raise DownloadError(f"HTTP {resp.status_code} {url}")
                resume = resp.status_code == 206 and start > 0
                if not resume:
                    start = 0
                content_len = int(resp.headers.get("content-length") or 0)
                file_total = start + content_len if content_len else (expected_size or 0)
                mode = "ab" if resume else "wb"
                done = start
                with part.open(mode) as f:
                    async for chunk in resp.aiter_bytes(self.chunk_size):
                        f.write(chunk)
                        done += len(chunk)
                        if on_progress:
                            await on_progress(base_done + done, total or file_total, label)
        except httpx.HTTPError as exc:
            raise DownloadError(f"网络错误 {type(exc).__name__}：{url}") from exc

        size = part.stat().st_size
        if expected_size and size != expected_size:
            raise DownloadError(f"下载不完整 {label or url}：{size}/{expected_size} 字节（重试会续传）")
        part.replace(dest)
        return dest
