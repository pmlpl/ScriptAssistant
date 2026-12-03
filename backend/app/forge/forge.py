"""工坊编排：探测 → 模型 → 下载 → 决策 → 构建 → 校验 → 样图 → 验收存模板。

后台任务（下载/出样图）记在内存 JobRegistry（app.state.forge），P3 纯 API 阶段够用；
任务态不落库——重启后丢失是可接受的，模板文件才是持久产物。
"""
from __future__ import annotations

import asyncio
import random
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.comfy.client import ComfyClient, ComfyError
from app.comfy.templates import list_templates, render, save_template
from app.comfy.validator import validate_workflow
from app.forge.builder import BUILDERS
from app.forge.catalog import (
    FOLDER_LOADERS,
    LOADER_ENUMS,
    TIER_LABELS,
    catalog_for,
    find_entry,
    hardware_tier,
)
from app.forge.decider import (
    SAMPLE_PROMPTS,
    SAMPLE_REGIONS,
    LLMDecider,
    RuleDecider,
    _finalize,
    build_context,
)
from app.forge.downloader import Downloader

BACKEND_DATA = Path(__file__).resolve().parents[2] / "data"
SAMPLES_DIR = BACKEND_DATA / "forge_samples"
_OVERRIDE_KEYS = frozenset({
    "width", "height", "steps", "cfg", "sampler", "scheduler", "denoise",
    "upscale_by", "hires_steps", "hires_denoise", "freeu", "region_strength",
    "face_detail", "face_denoise", "hand_detail", "hand_denoise",
})


class ForgeJob:
    def __init__(self, kind: str, label: str) -> None:
        self.id: str = uuid.uuid4().hex[:12]
        self.kind = kind
        self.label = label
        self.status = "pending"  # pending / running / done / error
        self.progress: dict[str, Any] = {}
        self.result: dict[str, Any] = {}
        self.error: str = ""
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.task: asyncio.Task | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "label": self.label, "status": self.status,
            "progress": self.progress, "result": self.result, "error": self.error,
            "created_at": self.created_at,
        }


class Forge:
    def __init__(
        self,
        comfy: ComfyClient,
        llm: Any = None,
        models_dir: str | Path | None = None,
        samples_dir: str | Path | None = None,
        downloader: Downloader | None = None,
    ) -> None:
        self.comfy = comfy
        self.llm = llm
        self.models_dir = Path(models_dir) if models_dir else None
        self.samples_dir = Path(samples_dir) if samples_dir else SAMPLES_DIR
        self.downloader = downloader or Downloader()
        self.jobs: dict[str, ForgeJob] = {}

    # ---- 探测 ----
    @staticmethod
    def loader_enum(object_info: dict[str, Any], loader: str, input_name: str) -> list[str]:
        """某个加载节点当前接受的可选值——这才是「ComfyUI 认不认这个模型」的权威清单。

        实测坑（2026-12-01）：`/models/diffusers` 在目录下载完后仍返回 []，而
        `/object_info` 的 DiffusersLoader.model_path 已列出 anything-v5。故模型探测一律走 object_info。
        """
        try:
            return list(object_info[loader]["input"]["required"][input_name][0])
        except (KeyError, TypeError, IndexError):
            return []

    async def local_models(self, tier: str, object_info: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """实机已有且在清单里的模型，按档位过滤（以 /object_info 枚举为准）。"""
        object_info = object_info if object_info is not None else await self.comfy.object_info()
        out = []
        for entry in catalog_for(tier):
            names = self.loader_enum(object_info, entry["loader"], LOADER_ENUMS[entry["loader"]])
            if entry["model_path"] in names:
                out.append(
                    {
                        "id": entry["id"],
                        "model_path": entry["model_path"],
                        "loader": entry["loader"],
                        "folder": entry["folder"],
                        "style": entry["style"],
                        "arch": entry.get("arch", "sd15"),
                    }
                )
        return out

    async def local_files(self, object_info: dict[str, Any]) -> dict[str, list[str]]:
        """展示用：各加载节点当前可选的本地模型。"""
        return {
            folder: self.loader_enum(object_info, loader, LOADER_ENUMS[loader])
            for folder, loader in FOLDER_LOADERS.items()
        }

    async def probe(self) -> dict[str, Any]:
        stats = await self.comfy.system_stats()
        device = (stats.get("devices") or [{}])[0]
        vram_total = int(device.get("vram_total") or 0)
        tier = hardware_tier(vram_total)
        object_info = await self.comfy.object_info()
        local_all = await self.local_files(object_info)
        local = await self.local_models(tier, object_info)
        catalog = [
            {
                "id": e["id"], "style": e["style"], "note": e["note"], "repo": e.get("repo"),
                "source": e["source"], "verified": e["verified"],
                "local": any(m["id"] == e["id"] for m in local),
            }
            for e in catalog_for(tier)
        ]
        return {
            "device": device.get("name"),
            "vram_total": vram_total,
            "vram_free": int(device.get("vram_free") or 0),
            "tier": tier,
            "tier_label": TIER_LABELS[tier],
            "local_models": local,
            "local_files": local_all,
            "catalog": catalog,
            "models_dir": str(self.models_dir) if self.models_dir else None,
            "templates": list_templates(),
        }

    # ---- 下载 ----
    def start_download(self, entry_id: str) -> ForgeJob:
        entry = find_entry(entry_id)
        if not self.models_dir:
            raise ValueError("未配置 COMFYUI_MODELS_DIR（ComfyUI 的 models 目录），无法下载")
        if entry["source"] == "civitai" and not self.downloader.civitai_token:
            raise PermissionError("Civitai 资源需要 CIVITAI_TOKEN，请提供后写入 .env")
        job = ForgeJob("download", entry_id)
        self.jobs[job.id] = job
        job.task = asyncio.create_task(self._do_download(job, entry))
        return job

    async def _do_download(self, job: ForgeJob, entry: dict[str, Any]) -> None:
        job.status = "running"
        try:
            target = self.models_dir / entry["folder"] / entry["model_path"]
            job.progress = {"done_bytes": 0, "total_bytes": 0, "current": "", "target": str(target)}

            async def on_progress(done: int, total: int, current: str) -> None:
                job.progress.update({"done_bytes": done, "total_bytes": total, "current": current})

            if entry["source"] == "hf":
                if entry.get("single_files"):
                    # 单文件权重（checkpoint）：只取清单列出的文件，落 models/<folder>/<文件名>
                    # 进度按该文件字节算（fetch 内部用 content-length），current 显示文件名
                    folder_dir = self.models_dir / entry["folder"]
                    files = []
                    for remote in entry["single_files"]:
                        dest = folder_dir / Path(remote).name
                        url = f"{self.downloader.hf_endpoint}/{entry['repo']}/resolve/main/{remote}"
                        await self.downloader.fetch(url, dest, on_progress=on_progress, label=remote)
                        files.append(dest)
                else:
                    files = await self.downloader.download_repo(
                        entry["repo"], target, tuple(entry.get("ignore_prefixes", ())), on_progress
                    )
            else:
                files = [await self.downloader.download_civitai(entry["civitai_id"], target / entry["model_path"], on_progress)]
            # 以 /object_info 枚举核实 ComfyUI 是否已识别（/models/* 对目录型文件夹不可靠）
            names = self.loader_enum(await self.comfy.object_info(), entry["loader"], LOADER_ENUMS[entry["loader"]])
            job.result = {
                "target": str(target),
                "files": len(files),
                "bytes": sum(f.stat().st_size for f in files if f.exists()),
                "visible_to_comfy": entry["model_path"] in names,
            }
            if entry["model_path"] not in names:
                raise ComfyError(f"下载完成但 ComfyUI 尚未识别 {entry['model_path']}（可能需要重启 ComfyUI）")
            job.status = "done"
        except Exception as exc:  # 后台任务：异常落 job，不抛
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}"

    # ---- 出样图 ----
    async def run(
        self,
        kind: str,
        decider: str = "rule",
        feedback: str | None = None,
        seed: int | None = None,
        overrides: dict[str, Any] | None = None,
        mode: str = "txt2img",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """走完决策→构建→校验→出图，返回样图与决策（不存模板，等用户验收）。

        mode：txt2img（单段，快）| hires（两段高清，慢但细节多）。
        model_id：rule 决策下显式指定本地模型（不传则按架构/风格偏好挑）。
        overrides：用户调参（width/height/steps/cfg/sampler/scheduler/upscale_by…），
        叠在决策之上后再过 `_finalize` 校验（模型/采样器仍必须在实机清单里）。
        """
        if kind not in SAMPLE_PROMPTS:
            raise ValueError(f"kind 只能是 {list(SAMPLE_PROMPTS)}")
        if mode not in BUILDERS:
            raise ValueError(f"mode 只能是 {list(BUILDERS)}")
        stats = await self.comfy.system_stats()
        device = (stats.get("devices") or [{}])[0]
        vram_total = int(device.get("vram_total") or 0)
        tier = hardware_tier(vram_total)
        object_info = await self.comfy.object_info()
        local = await self.local_models(tier, object_info)
        if not local:
            missing = [e["id"] for e in catalog_for(tier)]
            raise ValueError(f"本地没有 {tier} 档可用模型，请先在工坊下载（候选：{missing}）")
        ks = object_info["KSampler"]["input"]["required"]
        ctx = build_context(
            tier=tier, vram_total=vram_total, kind=kind, local_models=local,
            samplers=list(ks["sampler_name"][0]), schedulers=list(ks["scheduler"][0]), feedback=feedback,
        )
        chosen: Any = LLMDecider(self.llm) if decider == "llm" else RuleDecider(model_id)
        if decider == "llm" and self.llm is None:
            raise ValueError("LLM 未配置，无法用 llm 决策；请改用 decider=rule")
        decision = await chosen.decide(ctx)
        if overrides:
            unknown = sorted(set(overrides) - _OVERRIDE_KEYS)
            if unknown:
                raise ValueError(f"overrides 只允许 {sorted(_OVERRIDE_KEYS)}，收到 {unknown}")
            decision = _finalize({**decision, **overrides}, decision["source"], ctx)

        graph = BUILDERS[mode](decision)
        sample = SAMPLE_PROMPTS[kind]
        seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        render_kwargs: dict[str, Any] = {
            "prompt": ", ".join(x for x in (decision["positive_prefix"], sample["prompt"]) if x),
            "negative": ", ".join(x for x in (decision["negative"], sample["negative"]) if x),
            "seed": seed, "width": decision["width"], "height": decision["height"],
        }
        if mode == "hires_regions":  # 区域模板的样图要证明「左右各一个人」
            render_kwargs["prompt2"] = SAMPLE_REGIONS["prompt2"]
            render_kwargs["prompt3"] = SAMPLE_REGIONS["prompt3"]
        workflow = render(graph, **render_kwargs)
        # 校验的是渲染后的实图（占位符已替换），合法才提交
        errors = validate_workflow(workflow, object_info)
        if errors:
            raise ValueError("构建器产物未通过 /object_info 校验：" + "；".join(errors))

        started = time.monotonic()
        prompt_id = await self.comfy.queue_prompt(workflow)
        images = await self.comfy.wait(prompt_id)
        data = await self.comfy.view(images[0])
        elapsed = round(time.monotonic() - started, 2)

        self.samples_dir.mkdir(parents=True, exist_ok=True)
        # txt2img 沿用旧命名（兼容既有调用方）；hires 加 mode 标记便于对照
        tag = "" if mode == "txt2img" else f"{mode}-"
        sample_path = self.samples_dir / f"{kind}-{tag}{seed}-{prompt_id[:8]}.png"
        sample_path.write_bytes(data)
        return {
            "kind": kind,
            "mode": mode,
            "prompt_id": prompt_id,
            "seed": seed,
            "elapsed_sec": elapsed,
            "decision": decision,
            "workflow": graph,  # 带占位符的节点图，验收后原样存模板
            "default_negative": decision["negative"],
            "sample_file": sample_path.name,
            "sample_url": f"/api/comfy/forge/samples/{sample_path.name}",
        }

    async def run_spec(
        self, spec: dict[str, Any], kind: str, mode: str, seed: int | None = None
    ) -> dict[str, Any]:
        """按一份既有工作流参数直接出样图（不重新决策，供资产库「重出样图」用）。"""
        if kind not in SAMPLE_PROMPTS:
            raise ValueError(f"kind 只能是 {list(SAMPLE_PROMPTS)}")
        if mode not in BUILDERS:
            raise ValueError(f"mode 只能是 {list(BUILDERS)}")
        object_info = await self.comfy.object_info()
        graph = BUILDERS[mode](spec)
        sample = SAMPLE_PROMPTS[kind]
        seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        kwargs: dict[str, Any] = {
            "prompt": ", ".join(
                x for x in (str(spec.get("positive_prefix") or ""), sample["prompt"]) if x
            ),
            "negative": ", ".join(
                x for x in (str(spec.get("negative") or ""), sample["negative"]) if x
            ),
            "seed": seed,
            "width": int(spec.get("width", 512)),
            "height": int(spec.get("height", 768)),
        }
        if mode == "hires_regions":
            kwargs["prompt2"] = SAMPLE_REGIONS["prompt2"]
            kwargs["prompt3"] = SAMPLE_REGIONS["prompt3"]
        workflow = render(graph, **kwargs)
        errors = validate_workflow(workflow, object_info)
        if errors:
            raise ValueError("工作流节点图未通过 /object_info 校验：" + "；".join(errors))

        started = time.monotonic()
        prompt_id = await self.comfy.queue_prompt(workflow)
        images = await self.comfy.wait(prompt_id)
        data = await self.comfy.view(images[0])
        elapsed = round(time.monotonic() - started, 2)

        self.samples_dir.mkdir(parents=True, exist_ok=True)
        tag = "" if mode == "txt2img" else f"{mode}-"
        sample_path = self.samples_dir / f"{kind}-{tag}{seed}-{prompt_id[:8]}.png"
        sample_path.write_bytes(data)
        return {
            "kind": kind,
            "mode": mode,
            "prompt_id": prompt_id,
            "seed": seed,
            "elapsed_sec": elapsed,
            "decision": spec,
            "sample_file": sample_path.name,
            "sample_url": f"/api/comfy/forge/samples/{sample_path.name}",
        }

    # ---- 验收 ----
    def accept(
        self, name: str, kind: str, tier: str, decision: dict, workflow: dict, default_negative: str, sample_file: str | None = None
    ) -> Path:
        path = save_template(name, kind, tier, decision, workflow, default_negative)
        if sample_file:  # 样图使命结束，立即清理
            p = self.samples_dir / Path(sample_file).name
            if p.exists():
                p.unlink()
        return path
