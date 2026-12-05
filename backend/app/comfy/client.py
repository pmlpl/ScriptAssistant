"""ComfyUI 对接层——纯协议客户端（官方内置 HTTP API，无需插件）。全异步。

只认 JSON、节点、字节，不感知项目/角色/镜头（业务拼接在 services/prompt_factory）。
契约（ComfyUI Server API）：
  POST /prompt                       {"prompt": <API 格式工作流>} → {"prompt_id": ...}
  GET  /history/{prompt_id}          {} = 还在队列；{id: {"outputs": {...}, "status": {...}}} = 已结束
  GET  /view?filename=&subfolder=&type=   → 图片字节
  GET  /system_stats / /queue / /object_info / /models/{folder}；POST /interrupt
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException, Request

from app.config import settings

_log = logging.getLogger("app.comfy")

OFFLINE_MESSAGE = "ComfyUI 未就绪"

ImageRef = dict[str, Any]  # {"filename": str, "subfolder": str, "type": "output"|"temp"}


class ComfyError(Exception):
    """ComfyUI 返回错误或响应不合规（在线但不可用）。

    `details` 带结构化错误体（P9 护栏：失败必须把 node_errors 原样带回去，不能只剩一句话）。
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = details or {}


class ComfyOffline(ComfyError):
    """连不上 ComfyUI（未启动 / 地址错）。"""


class ComfyJobError(ComfyError):
    """工作流已提交但执行失败（节点报错 / OOM）。"""


def _error_details(resp: httpx.Response) -> dict[str, Any]:
    """把 400 响应体里的 node_errors / error 原样抠出来（结构化，不加工）。"""
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001 - 非 JSON 就没结构化错误可用
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, Any] = {}
    if data.get("node_errors"):
        out["node_errors"] = data["node_errors"]
    if data.get("error"):
        out["error"] = data["error"]
    return out


def _error_brief(resp: httpx.Response) -> str:
    """ComfyUI 的 400 会带 node_errors：抽出「哪个节点、什么原因」，比原样截 300 字有用。"""
    text = resp.text or ""
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001 - 非 JSON 直接回原文
        return text[:300]
    if not isinstance(data, dict):
        return text[:300]
    bits: list[str] = []
    err = data.get("error")
    if isinstance(err, dict):
        for key in ("message", "details"):
            if err.get(key):
                bits.append(str(err[key]))
    elif err:
        bits.append(str(err))
    for node, info in (data.get("node_errors") or {}).items():
        if not isinstance(info, dict):
            continue
        cls = info.get("class_type") or info.get("node_type") or node
        for item in (info.get("errors") or [])[:2]:
            msg = item.get("message") or item.get("details") or ""
            if msg:
                bits.append(f"节点 {cls}：{msg}")
    return "；".join(bits)[:600] if bits else text[:300]


class ComfyClient:
    """薄封装：每个方法对应一个官方端点；异常统一成 ComfyError 三类。"""

    def __init__(
        self,
        base_url: str | None = None,
        job_timeout: float | None = None,
        poll_interval: float = 1.0,
        http_timeout: float = 30.0,
    ) -> None:
        self.base_url = (base_url or settings.comfyui_base_url).rstrip("/")
        self.job_timeout = job_timeout or settings.comfyui_timeout
        self.poll_interval = poll_interval
        # 本机 ComfyUI 不走系统代理（机器挂 Privoxy 时 127.0.0.1 请求会被代理吞掉）
        localhost = urlparse(self.base_url).hostname in ("127.0.0.1", "localhost", "::1")
        self._http = httpx.AsyncClient(
            base_url=self.base_url, timeout=http_timeout, trust_env=not localhost
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    # ---- 基础请求 ----
    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = await self._http.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            raise ComfyOffline(
                f"{OFFLINE_MESSAGE}：无法连接 {self.base_url}（{type(exc).__name__}）"
            ) from exc
        except httpx.TransportError as exc:
            raise ComfyError(f"ComfyUI 传输错误 {path}：{type(exc).__name__}") from exc
        if resp.status_code >= 400:
            raise ComfyError(
                f"ComfyUI {method} {path} → {resp.status_code}: {_error_brief(resp)}",
                details=_error_details(resp),
            )
        return resp

    async def _get(self, path: str, params: dict | None = None) -> Any:
        resp = await self._request("GET", path, params=params)
        return resp.json()

    async def _post(self, path: str, payload: dict) -> Any:
        resp = await self._request("POST", path, json=payload)
        return resp.json()

    # ---- 官方端点 ----
    async def system_stats(self) -> dict:
        return await self._get("/system_stats")

    async def upload_image(self, filename: str, data: bytes) -> str:
        """把本地图片放进 ComfyUI 的 input 目录，返回 LoadImage 能用的文件名。

        不能直接写 COMFYUI_DIR/input：ComfyUI 可能改了 input 路径或走 extra_model_paths，
        官方 /upload/image 是唯一可靠入口。
        """
        try:
            resp = await self._http.post(
                "/upload/image",
                files={"image": (filename, data, "image/png")},
                data={"overwrite": "true", "type": "input"},
            )
        except httpx.TransportError as exc:
            raise ComfyError(f"ComfyUI 传输错误 /upload/image：{type(exc).__name__}") from exc
        if resp.status_code >= 400:
            raise ComfyError(
                f"ComfyUI POST /upload/image → {resp.status_code}: {_error_brief(resp)}"
            )
        info = resp.json() if resp.content else {}
        name = str(info.get("name") or filename)
        sub = str(info.get("subfolder") or "")
        return f"{sub}/{name}" if sub else name

    async def queue_info(self) -> dict:
        return await self._get("/queue")

    async def object_info(self) -> dict:
        """全部节点规格（构造器/校验器的事实源）。"""
        return await self._get("/object_info")

    async def models(self, folder: str) -> list[str]:
        """某模型目录下的本地条目，如 checkpoints / diffusers / loras。"""
        try:
            data = await self._get(f"/models/{folder}")
        except ComfyError:
            return []  # 老版本无此目录时 404 → 视为空
        return list(data) if isinstance(data, list) else []

    async def queue_prompt(self, workflow: dict) -> str:
        """提交 API 格式工作流，返回 prompt_id。"""
        data = await self._post("/prompt", {"prompt": workflow})
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"ComfyUI 未返回 prompt_id：{str(data)[:300]}")
        return str(prompt_id)

    async def history(self, prompt_id: str) -> dict | None:
        """还在队列/执行中返回 None；结束返回 {outputs, status}。"""
        data = await self._get(f"/history/{prompt_id}")
        return data.get(prompt_id) if isinstance(data, dict) else None

    async def view(self, image: ImageRef) -> bytes:
        resp = await self._request(
            "GET",
            "/view",
            params={
                "filename": image.get("filename", ""),
                "subfolder": image.get("subfolder", ""),
                "type": image.get("type", "output"),
            },
        )
        return resp.content

    async def interrupt(self) -> None:
        await self._post("/interrupt", {})

    # ---- 组合 ----
    async def probe(self) -> dict:
        """健康快照：在线状态 + 硬件 + 队列。"""
        stats = await self.system_stats()
        queue = await self.queue_info()
        device = (stats.get("devices") or [{}])[0]
        system = stats.get("system", {})
        return {
            "online": True,
            "base_url": self.base_url,
            "comfyui_version": system.get("comfyui_version"),
            "device": device.get("name"),
            "vram_total": device.get("vram_total", 0),
            "vram_free": device.get("vram_free", 0),
            "ram_total": system.get("ram_total", 0),
            "ram_free": system.get("ram_free", 0),
            "queue_running": len(queue.get("queue_running", [])),
            "queue_pending": len(queue.get("queue_pending", [])),
        }

    async def wait(
        self,
        prompt_id: str,
        timeout: float | None = None,
        on_progress: Any = None,
    ) -> list[ImageRef]:
        """轮询 history 直到结束，返回产出图片引用。执行失败抛 ComfyJobError。"""
        limit = timeout or self.job_timeout
        start = time.monotonic()
        elapsed = 0.0
        while True:
            record = await self.history(prompt_id)
            if record is not None:
                status = record.get("status") or {}
                if status.get("status_str") == "error":
                    raise ComfyJobError(
                        f"ComfyUI 执行失败：{_error_text(status)}；prompt_id={prompt_id}",
                        details=_job_error_details(status),
                    )
                images: list[ImageRef] = []
                # 按节点 id **从大到小**取图：多段工作流（dynamic_mask 的阶段 1 预览 12 /
                # 阶段 2 成图 59）里，最终产出是 id 最大的那个输出节点，取第一张才是最终图。
                outputs = record.get("outputs") or {}
                for node_id in sorted(
                    outputs.keys(), key=lambda k: int(k) if str(k).isdigit() else -1, reverse=True
                ):
                    out = outputs.get(node_id) or {}
                    for img in out.get("images") or []:
                        if img.get("filename"):
                            images.append(img)
                if not images:
                    raise ComfyJobError(f"ComfyUI 执行完成但没有产出图片；prompt_id={prompt_id}")
                return images
            if elapsed >= limit:
                raise ComfyError(f"出图超时（{limit:.0f}s）；prompt_id={prompt_id}")
            if on_progress:
                on_progress(elapsed)
            await asyncio.sleep(self.poll_interval)
            elapsed = time.monotonic() - start


def _job_error_details(status: dict) -> dict[str, Any]:
    """执行期报错的结构化形态：哪个节点、什么类型、什么异常。"""
    for msg in status.get("messages") or []:
        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
            details = msg[1] if isinstance(msg[1], dict) else {}
            return {
                "node_id": details.get("node_id"),
                "node_type": details.get("node_type"),
                "message": details.get("exception_message", ""),
            }
    return {}


def _error_text(status: dict) -> str:
    """从 history.status.messages 里提取最可读的一条错误。"""
    for msg in status.get("messages") or []:
        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
            details = msg[1] if isinstance(msg[1], dict) else {}
            return (
                f"节点 {details.get('node_id')} {details.get('node_type')}："
                f"{details.get('exception_message', '')}"
            )
    return str(status.get("messages", ""))[:300]


def get_comfy(request: Request) -> ComfyClient:
    """FastAPI 依赖：从 app.state 取 Comfy 客户端（测试时可覆盖）。"""
    comfy = getattr(request.app.state, "comfy", None)
    if comfy is None:
        raise HTTPException(status_code=503, detail=OFFLINE_MESSAGE)
    return comfy


def comfy_http_error(exc: Exception) -> HTTPException:
    """把 Comfy/业务异常映射成 HTTP 错误：离线 503、执行失败 502、缺前置 409。"""
    if isinstance(exc, ComfyOffline):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, ComfyError):
        return HTTPException(status_code=502, detail=str(exc))
    if isinstance(exc, (LookupError, FileNotFoundError)):
        return HTTPException(status_code=409, detail=str(exc.args[0]) if exc.args else str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=409, detail=str(exc))
    _log.exception("出图链路未预期异常")
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
