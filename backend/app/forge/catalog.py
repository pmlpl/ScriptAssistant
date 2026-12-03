"""硬件档位 + 可下载模型清单。档位规则来自 docs/03：≥12G 可上 SDXL/FLUX 量化版；≤8G 走轻量。

清单条目带 verified 标记：只有 2026-12-01 在 hf-mirror 上实跑 HEAD/API 核实过
ungated 的条目才是 True；其余是档位占位，下载前必须重新核实。
"""
from __future__ import annotations

from typing import Any

LITE_TIER = "lite"
MID_TIER = "mid"
TIER_LABELS = {
    LITE_TIER: "≤12G 轻量档（SD1.5 / SDXL）",
    MID_TIER: "≥12G 可上 SDXL/FLUX 量化版",
}
# 加载节点 → 它的「模型名」输入（探测本地模型时读 /object_info 里这个输入的枚举）
LOADER_ENUMS = {
    "CheckpointLoaderSimple": "ckpt_name",
    "DiffusersLoader": "model_path",
    "LoraLoader": "lora_name",
    "VAELoader": "vae_name",
}
# 模型目录 → 负责加载它的节点（probe 展示 local_files 用）
FOLDER_LOADERS = {
    "checkpoints": "CheckpointLoaderSimple",
    "diffusers": "DiffusersLoader",
    "loras": "LoraLoader",
    "vae": "VAELoader",
}

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "animagine-xl-4.0",
        "tier": LITE_TIER,
        "loader": "CheckpointLoaderSimple",
        "folder": "checkpoints",
        "model_path": "animagine-xl-4.0.safetensors",
        "source": "hf",
        "repo": "cagliostrolab/animagine-xl-4.0",
        "single_files": ["animagine-xl-4.0.safetensors"],
        "format": "checkpoint",
        "arch": "sdxl",
        "style": "anime",
        "note": "SDXL 动漫向新模型，质量代差优于 SD1.5；单文件 6.5GB 落 models/checkpoints；"
        "6G 显存可跑（自动低显存），单图约 1-2 分钟",
        "verified": True,
        "positive_prefix": "masterpiece, high score, great score, absurdres",
        "negative": "lowres, bad anatomy, bad hands, extra fingers, missing fingers, "
        "text, watermark, signature, username, blurry, worst quality, low quality, "
        "jpeg artifacts, artist name",
    },
    {
        "id": "anything-v5",
        "tier": LITE_TIER,
        "loader": "DiffusersLoader",
        "folder": "diffusers",
        "model_path": "anything-v5",
        "source": "hf",
        "repo": "stablediffusionapi/anything-v5",
        "format": "diffusers",
        "arch": "sd15",
        "style": "anime",
        "note": "日系动漫，贴合漫剧；diffusers 目录格式（fp32），约 4.1GB，落 models/diffusers/anything-v5",
        "verified": True,
        "ignore_prefixes": ("safety_checker/", "*.bin", "*.ckpt", "*.msgpack", "*.onnx", "*.h5"),
        "positive_prefix": "masterpiece, best quality",
        "negative": "lowres, bad anatomy, bad hands, extra fingers, missing fingers, "
        "extra limbs, malformed limbs, mutated hands, fused fingers, "
        "text, watermark, signature, username, blurry, worst quality, low quality",
    },
    {
        "id": "dreamshaper-8",
        "tier": LITE_TIER,
        "loader": "DiffusersLoader",
        "folder": "diffusers",
        "model_path": "DreamShaper_8",
        "source": "hf",
        "repo": "Lykon/dreamshaper-8",
        "format": "diffusers",
        "arch": "sd15",
        "style": "general",
        "note": "通用/写实向；diffusers 目录格式",
        "verified": True,
        "ignore_prefixes": ("safety_checker/", "*.bin", "*.ckpt", "*.msgpack", "*.onnx", "*.h5"),
        "positive_prefix": "masterpiece, best quality, highly detailed",
        "negative": "lowres, bad anatomy, bad hands, extra fingers, text, watermark, blurry, worst quality",
    },
    {
        "id": "sdxl-base-1.0",
        "tier": MID_TIER,
        "loader": "CheckpointLoaderSimple",
        "folder": "checkpoints",
        "model_path": "sd_xl_base_1.0.safetensors",
        "source": "civitai",
        "civitai_id": "57818",
        "format": "checkpoint",
        "style": "general",
        "note": "≥12G 档占位条目，本机 6GB 不用；未核实下载源（Civitai 多需 token）",
        "verified": False,
        "positive_prefix": "masterpiece, best quality",
        "negative": "lowres, bad anatomy, text, watermark, worst quality",
    },
]


def hardware_tier(vram_total: int) -> str:
    """按显存定档（docs/03 口径：≥12G 中档；其余轻量）。"""
    return MID_TIER if vram_total >= 12 * 1024**3 else LITE_TIER


def catalog_for(tier: str) -> list[dict[str, Any]]:
    return [e for e in MODEL_CATALOG if e["tier"] == tier]


def find_entry(entry_id: str) -> dict[str, Any]:
    for e in MODEL_CATALOG:
        if e["id"] == entry_id:
            return e
    raise KeyError(f"模型清单里没有 {entry_id!r}（可选：{[e['id'] for e in MODEL_CATALOG]}）")


