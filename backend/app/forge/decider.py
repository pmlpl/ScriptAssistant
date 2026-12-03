"""决策层：LLM 只做决策，节点图由 builder.py 确定性生成——绝不手搓 JSON。

DecisionSpec（dict，可直接 JSON 落模板）：
  model: {loader, model_path, repo?}   用哪个本地模型（model_path 必须在实机清单里）
  width, height, steps, cfg, sampler, scheduler, denoise
  positive_prefix, negative            质量前缀 / 负向（英文 tag）
  rationale                             决策理由（给人看）
  source                                rule | llm
"""
from __future__ import annotations

from typing import Any, Protocol

from app.forge.catalog import LITE_TIER, find_entry

SAMPLE_PROMPTS: dict[str, dict[str, str]] = {
    # 工坊样图用的固定测试提示词（不含任何项目内容），只为验收模型/采样器表现
    "character": {
        "prompt": "1girl, solo, long black hair, school uniform, full body, standing, "
        "character sheet, multiple views, front view, side view, back view, white background",
        "negative": "lowres, bad anatomy, bad hands, text, watermark, worst quality",
    },
    "shot": {
        "prompt": "1girl, solo, long black hair, school uniform, standing at train station exit, "
        "city skyline, overcast sky, luggage, wide shot, anime style",
        "negative": "lowres, bad anatomy, bad hands, text, watermark, worst quality",
    },
}

# 区域条件（双人）样图用的两个角色测试提示词：验收模板时看左右各一个人是否成立
SAMPLE_REGIONS: dict[str, str] = {
    "prompt2": "1girl, solo, long black hair, school uniform, standing, full body",
    "prompt3": "1boy, solo, short black hair, black jacket, standing, full body",
}

# 档位默认参数：按模型架构分（SD1.5 原生 512，SDXL 原生 1024 系）
# upscale_by / hires_steps / hires_denoise 供 build_hires 用；SDXL 在 6G 显存上放大倍数收敛
_RULE_PARAMS: dict[str, dict[str, dict[str, Any]]] = {
    "sd15": {
        "character": {"width": 512, "height": 768, "steps": 28, "cfg": 7.0,
                      "upscale_by": 1.5, "hires_steps": 12, "hires_denoise": 0.5},
        "shot": {"width": 512, "height": 768, "steps": 26, "cfg": 7.0,
                 "upscale_by": 1.5, "hires_steps": 12, "hires_denoise": 0.5},
    },
    "sdxl": {
        "character": {"width": 832, "height": 1216, "steps": 28, "cfg": 5.0,
                      "upscale_by": 1.2, "hires_steps": 10, "hires_denoise": 0.45},
        "shot": {"width": 832, "height": 1216, "steps": 26, "cfg": 5.0,
                 "upscale_by": 1.2, "hires_steps": 10, "hires_denoise": 0.45},
    },
}
DEFAULT_ARCH = "sd15"
_RULE_SAMPLER = {"sampler": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}

SYSTEM_DECIDE = (
    "你是出图工作流参数决策师。依据硬件档位、本地模型、可用采样器与用户反馈，"
    "只输出 JSON 决策："
    '{"model":{"loader":"DiffusersLoader|CheckpointLoaderSimple","model_path":"本地模型名"},'
    '"width":512,"height":768,"steps":26,"cfg":7.0,'
    '"sampler":"dpmpp_2m","scheduler":"karras","denoise":1.0,'
    '"positive_prefix":"英文质量前缀tag","negative":"英文负向tag","rationale":"一句话理由"}。'
    "铁律：model_path 只能从本地模型清单里选；sampler/scheduler 只能从给定清单里选；"
    "显存不足时降分辨率/步数，不要硬上。禁输出 JSON 以外文字。"
)


class Decider(Protocol):
    async def decide(self, ctx: dict[str, Any]) -> dict[str, Any]: ...


def build_context(
    *,
    tier: str,
    vram_total: int,
    kind: str,
    local_models: list[dict[str, Any]],
    samplers: list[str],
    schedulers: list[str],
    feedback: str | None = None,
) -> dict[str, Any]:
    """把实机事实整理成决策上下文（Rule 与 LLM 共用同一输入）。"""
    return {
        "tier": tier,
        "vram_gb": round(vram_total / 1024**3, 1),
        "kind": kind,
        "local_models": local_models,
        "samplers": samplers,
        "schedulers": schedulers,
        "feedback": feedback,
    }


def _finalize(spec: dict[str, Any], source: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """校验并补全决策：模型/采样器必须在实机清单里，不合法直接抛错（不手搓）。"""
    local = {m["model_path"]: m for m in ctx["local_models"]}
    model = dict(spec.get("model") or {})
    path = str(model.get("model_path", ""))
    if path not in local:
        raise ValueError(f"决策选了本地不存在的模型 {path!r}（本地：{sorted(local)}）")
    if str(model.get("loader") or "") != local[path]["loader"]:
        model["loader"] = local[path]["loader"]
    sampler = spec.get("sampler", _RULE_SAMPLER["sampler"])
    scheduler = spec.get("scheduler", _RULE_SAMPLER["scheduler"])
    if sampler not in ctx["samplers"]:
        raise ValueError(f"决策选了不可用的采样器 {sampler!r}")
    if scheduler not in ctx["schedulers"]:
        raise ValueError(f"决策选了不可用的调度器 {scheduler!r}")
    # 分辨率/放大倍数等默认值随模型架构走（SDXL 的 1024 系 vs SD1.5 的 512 系）
    arch = str(local[path].get("arch") or DEFAULT_ARCH)
    defaults = _RULE_PARAMS.get(arch, _RULE_PARAMS[DEFAULT_ARCH]).get(
        ctx["kind"], _RULE_PARAMS[DEFAULT_ARCH]["shot"]
    )
    out = {
        "model": model,
        "arch": arch,
        "width": int(spec.get("width", defaults["width"])),
        "height": int(spec.get("height", defaults["height"])),
        "steps": int(spec.get("steps", defaults["steps"])),
        "cfg": float(spec.get("cfg", defaults["cfg"])),
        "sampler": sampler,
        "scheduler": scheduler,
        "denoise": float(spec.get("denoise", _RULE_SAMPLER["denoise"])),
        "upscale_by": float(spec.get("upscale_by", defaults["upscale_by"])),
        "hires_steps": int(spec.get("hires_steps", defaults["hires_steps"])),
        "hires_denoise": float(spec.get("hires_denoise", defaults["hires_denoise"])),
        "freeu": bool(spec.get("freeu", True)),
        "region_strength": float(spec.get("region_strength", 0.75)),
        "positive_prefix": str(spec.get("positive_prefix", "")),
        "negative": str(spec.get("negative", "")),
        "rationale": str(spec.get("rationale", "")),
        "source": source,
    }
    # 分辨率对齐到 8 的倍数（latent 要求）
    out["width"] -= out["width"] % 8
    out["height"] -= out["height"] % 8
    return out


def _rank(m: dict[str, Any]) -> tuple[bool, bool]:
    """Rule 决策的挑模型偏好：架构越新越好，动漫向优先。"""
    return (str(m.get("arch") or "") == "sdxl", str(m.get("style") or "") == "anime")


class RuleDecider:
    """零成本档位表：按偏好挑本地模型（可显式指定），套架构默认参数。"""

    source = "rule"

    def __init__(self, preferred_id: str | None = None) -> None:
        self.preferred_id = preferred_id

    async def decide(self, ctx: dict[str, Any]) -> dict[str, Any]:
        if not ctx["local_models"]:
            raise ValueError("本地没有可用模型，请先在工坊下载")
        if self.preferred_id:
            matched = [m for m in ctx["local_models"] if m["id"] == self.preferred_id]
            if not matched:
                raise ValueError(
                    f"指定的模型 {self.preferred_id!r} 不在本地清单"
                    f"（本地：{[m['id'] for m in ctx['local_models']]}）"
                )
            local = matched[0]
        else:
            local = sorted(ctx["local_models"], key=_rank, reverse=True)[0]
        entry = find_entry(local["id"]) if local.get("id") else {}
        arch = str(local.get("arch") or DEFAULT_ARCH)
        params = _RULE_PARAMS.get(arch, _RULE_PARAMS[DEFAULT_ARCH]).get(
            ctx["kind"], _RULE_PARAMS[DEFAULT_ARCH]["shot"]
        )
        rationale = (
            f"{ctx['tier']} 档、显存 {ctx['vram_gb']}G：{local['model_path']}（{arch}），"
            f"{params['width']}x{params['height']} / {params['steps']} 步 / cfg {params['cfg']}"
        )
        return _finalize(
            {
                "model": {"loader": local["loader"], "model_path": local["model_path"]},
                **params,
                **_RULE_SAMPLER,
                "positive_prefix": entry.get("positive_prefix", "masterpiece, best quality"),
                "negative": entry.get("negative", ""),
                "rationale": rationale,
            },
            self.source,
            ctx,
        )


class LLMDecider:
    """DeepSeek 决策（真实调用须用户点名；验证用 FakeLLM）。"""

    source = "llm"

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    async def decide(self, ctx: dict[str, Any]) -> dict[str, Any]:
        user = (
            f"硬件档位：{ctx['tier']}（显存 {ctx['vram_gb']}G）\n"
            f"模板用途 kind：{ctx['kind']}\n"
            f"本地模型清单：{ctx['local_models']}\n"
            f"可用 sampler：{ctx['samplers']}\n"
            f"可用 scheduler：{ctx['schedulers']}\n"
            f"用户对上一版的反馈：{ctx.get('feedback') or '（首次）'}\n"
            "请只输出决策 JSON。"
        )
        data = await self.llm.chat_json(SYSTEM_DECIDE, user)
        return _finalize(data, self.source, ctx)


__all__ = [
    "LITE_TIER",
    "SAMPLE_PROMPTS",
    "SYSTEM_DECIDE",
    "Decider",
    "RuleDecider",
    "LLMDecider",
    "build_context",
]
