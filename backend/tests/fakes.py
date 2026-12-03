"""ComfyUI 替身：内存里的「提交 → 队列 → history → 取图」，不碰真实服务。

接口与 app.comfy.client.ComfyClient 对齐（鸭子类型，路由层通过依赖注入拿到它）。
提交时会用真实节点规格（tests/fixtures/object_info_core.json）校验工作流，不合法直接让测试失败——
这就是「不合法不出手」在测试侧的体现。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from app.comfy.client import ComfyJobError, ComfyOffline
from app.comfy.validator import validate_workflow

FIXTURE = Path(__file__).parent / "fixtures" / "object_info_core.json"

# 1x1 透明 PNG
PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c63f8"
    "ffff3f030008fc02fea79aa0a00000000049454e44ae426082"
)
DEFAULT_LOCAL: dict[str, list[str]] = {
    "checkpoints": [],
    "diffusers": ["anything-v5"],
    "loras": [],
    "vae": [],
}


def load_object_info() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class FakeComfy:
    def __init__(
        self,
        local: dict[str, list[str]] | None = None,
        online: bool = True,
        fail_job: bool = False,
    ) -> None:
        self.base_url = "http://fake-comfy"
        self.online = online
        self.fail_job = fail_job
        self.local = copy.deepcopy(local if local is not None else DEFAULT_LOCAL)
        self.submitted: list[dict[str, Any]] = []
        self.views = 0
        self.interrupted = 0

    async def aclose(self) -> None:
        return None

    async def system_stats(self) -> dict[str, Any]:
        if not self.online:
            raise ComfyOffline("ComfyUI 未就绪：无法连接 http://fake-comfy（ConnectError）")
        return {
            "system": {"comfyui_version": "0.46.3", "ram_total": 32 * 1024**3, "ram_free": 12 * 1024**3},
            "devices": [
                {"name": "fake RTX 3060 Laptop", "vram_total": 6 * 1024**3, "vram_free": 5 * 1024**3}
            ],
        }

    async def queue_info(self) -> dict[str, Any]:
        return {"queue_running": [], "queue_pending": []}

    async def object_info(self) -> dict[str, Any]:
        oi = load_object_info()
        oi["DiffusersLoader"]["input"]["required"]["model_path"][0] = list(self.local["diffusers"])
        oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = list(self.local["checkpoints"])
        return oi

    async def models(self, folder: str) -> list[str]:
        if not self.online:
            raise ComfyOffline("ComfyUI 未就绪")
        return list(self.local.get(folder, []))

    async def queue_prompt(self, workflow: dict[str, Any]) -> str:
        if not self.online:
            raise ComfyOffline("ComfyUI 未就绪：无法连接")
        errors = validate_workflow(workflow, await self.object_info())
        assert not errors, f"FakeComfy 拒绝了不合法的工作流：{errors}"
        self.submitted.append(workflow)
        return f"prompt-{len(self.submitted):08d}"

    async def history(self, prompt_id: str) -> dict[str, Any]:
        status = "error" if self.fail_job else "success"
        return {
            "outputs": {"9": {"images": [{"filename": f"{prompt_id}.png", "subfolder": "", "type": "temp"}]}},
            "status": {
                "status_str": status,
                "completed": True,
                "messages": [["execution_error", {"node_id": "7", "node_type": "KSampler",
                                                   "exception_message": "CUDA out of memory"}]]
                             if self.fail_job else [],
            },
        }

    async def view(self, image: dict[str, Any]) -> bytes:
        self.views += 1
        return PNG_1X1

    async def wait(self, prompt_id: str, timeout: float | None = None, on_progress: Any = None) -> list[dict]:
        record = await self.history(prompt_id)
        if record["status"]["status_str"] == "error":
            raise ComfyJobError(f"ComfyUI 执行失败：CUDA out of memory；prompt_id={prompt_id}")
        return record["outputs"]["9"]["images"]

    async def interrupt(self) -> None:
        self.interrupted += 1

    async def probe(self) -> dict[str, Any]:
        stats = await self.system_stats()
        device = stats["devices"][0]
        system = stats["system"]
        return {
            "online": True, "base_url": self.base_url, "comfyui_version": system["comfyui_version"],
            "device": device["name"], "vram_total": device["vram_total"], "vram_free": device["vram_free"],
            "ram_total": system["ram_total"], "ram_free": system["ram_free"],
            "queue_running": 0, "queue_pending": 0,
        }
