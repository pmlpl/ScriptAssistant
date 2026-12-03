"""确定性构建器：DecisionSpec → API 格式节点图（带占位符）。绝不手搓 JSON。

节点图（txt2img，PreviewImage 不落 ComfyUI output 目录）：
  3  Loader（CheckpointLoaderSimple / DiffusersLoader，按决策）→ MODEL, CLIP, VAE
  4  CLIPTextEncode  正向 {{prompt}}
  5  CLIPTextEncode  负向 {{negative}}
  6  EmptyLatentImage {{width}} x {{height}}
  7  KSampler        seed={{seed}}，采样参数来自决策
  8  VAEDecode
  9  PreviewImage    type=temp，由 harness 取字节自己落盘
"""
from __future__ import annotations

from typing import Any

_LOADER_INPUT = {"DiffusersLoader": "model_path", "CheckpointLoaderSimple": "ckpt_name"}
# FreeU_V2 默认强度（ComfyUI 官方推荐值）；纯 UNet 侧改造，不增加采样步数
_FREEU_DEFAULTS = {"b1": 1.3, "b2": 1.4, "s1": 0.9, "s2": 0.2}


def _add_detailer(
    graph: dict[str, Any],
    spec: dict[str, Any],
    image_src: list[Any],
    model_src: list[Any],
    positive: list[Any],
    *,
    det_id: str,
    node_id: str,
    model_name: str,
    denoise_key: str,
    default_denoise: float,
) -> list[Any]:
    """解码图 → 检测器 → FaceDetailer（也用于修手：节点通用，只换检测模型）。

    FaceDetailer 的 required 输入很多且都有默认值，API 格式必须逐个给全，缺一个 ComfyUI 就报错。
    """
    graph[det_id] = {
        "class_type": "UltralyticsDetectorProvider",
        "inputs": {"model_name": model_name},
    }
    graph[node_id] = {
        "class_type": "FaceDetailer",
        "inputs": {
            "image": image_src,
            "model": model_src,
            "clip": ["3", 1],
            "vae": ["3", 2],
            "positive": positive,
            "negative": ["5", 0],
            "bbox_detector": [det_id, 0],
            "guide_size": float(spec.get("face_guide_size", 512)),
            "guide_size_for": True,
            "max_size": float(spec.get("face_max_size", 1024)),
            "seed": "{{seed}}",
            "steps": int(spec.get("face_steps", spec.get("steps", 26))),
            "cfg": float(spec.get("cfg", 7.0)),
            "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
            "scheduler": str(spec.get("scheduler", "karras")),
            "denoise": float(spec.get(denoise_key, default_denoise)),
            "feather": 5,
            "noise_mask": True,
            "force_inpaint": True,
            "bbox_threshold": float(spec.get("face_bbox_threshold", 0.5)),
            "bbox_dilation": int(spec.get("face_bbox_dilation", 10)),
            "bbox_crop_factor": float(spec.get("face_bbox_crop_factor", 3.0)),
            "sam_detection_hint": "center-1",
            "sam_dilation": 0,
            "sam_threshold": 0.93,
            "sam_bbox_expansion": 0,
            "sam_mask_hint_threshold": 0.7,
            "sam_mask_hint_use_negative": "False",
            "drop_size": 10,
            "wildcard": "",
            "cycle": 1,
        },
    }
    return [node_id, 0]


def _add_face_detail(
    graph: dict[str, Any],
    spec: dict[str, Any],
    image_src: list[Any],
    model_src: list[Any],
    positive: list[Any],
) -> list[Any]:
    """可选细节修复段：face_detail 修脸 → hand_detail 修手（顺序执行，后者吃前者输出）。"""
    if spec.get("face_detail"):
        image_src = _add_detailer(
            graph, spec, image_src, model_src, positive,
            det_id="40", node_id="41",
            model_name=str(spec.get("face_bbox_model", "bbox/face_yolov8m.pt")),
            denoise_key="face_denoise", default_denoise=0.4,
        )
    if spec.get("hand_detail"):
        image_src = _add_detailer(
            graph, spec, image_src, model_src, positive,
            det_id="42", node_id="43",
            model_name=str(spec.get("hand_bbox_model", "bbox/hand_yolov8s.pt")),
            denoise_key="hand_denoise", default_denoise=0.45,
        )
    return image_src


def build_txt2img(spec: dict[str, Any]) -> dict[str, Any]:
    """spec 为 decider 产出的 DecisionSpec；返回带占位符的节点字典。"""
    model = spec.get("model") or {}
    loader = str(model.get("loader", "CheckpointLoaderSimple"))
    if loader not in _LOADER_INPUT:
        raise ValueError(f"不支持的加载器 {loader!r}（可选：{list(_LOADER_INPUT)}）")
    graph = {
        "3": {
            "class_type": loader,
            "inputs": {_LOADER_INPUT[loader]: str(model.get("model_path", ""))},
        },
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}", "clip": ["3", 1]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{negative}}", "clip": ["3", 1]}},
        "6": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": "{{width}}", "height": "{{height}}", "batch_size": 1},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "seed": "{{seed}}",
                "steps": int(spec.get("steps", 26)),
                "cfg": float(spec.get("cfg", 7.0)),
                "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
                "scheduler": str(spec.get("scheduler", "karras")),
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "denoise": float(spec.get("denoise", 1.0)),
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 2]}},
    }
    image_src: list[Any] = ["8", 0]
    if spec.get("face_detail") or spec.get("hand_detail"):
        image_src = _add_face_detail(graph, spec, image_src, ["3", 0], ["4", 0])
    graph["9"] = {"class_type": "PreviewImage", "inputs": {"images": image_src}}
    return graph


def build_hires(spec: dict[str, Any], regions: bool = False) -> dict[str, Any]:
    """两段式高清工作流（hires fix）：基础采样 → 潜空间放大 → 低 denoise 二次采样。

    regions=True 时叠加**区域条件**（左右分栏）：{{prompt}} 只放画面/画风，两个角色各占
    一半画布（ConditioningSetArea），解决「双人镜头只画出一个人」——实测单条 conditioning
    里写两个角色，SDXL 仍只画一个；分区域后两个都能稳定出现。

    节点图（regions 模式）：
      3  Loader ──► 20 FreeU_V2 ──► 7 KSampler（基础）
      4  encode {{prompt}}（全局：画面/画风）──┐
      30 encode {{prompt2}} → 31 SetArea(左半) ─┼─► 34 Combine ─► 35 Combine ─► 采样 positive
      32 encode {{prompt3}} → 33 SetArea(右半) ─┘
      7 ─► 8 LatentUpscaleBy ─► 9 KSampler（二段）─► 10 VAEDecode ─► 11 PreviewImage
    """
    model = spec.get("model") or {}
    loader = str(model.get("loader", "CheckpointLoaderSimple"))
    if loader not in _LOADER_INPUT:
        raise ValueError(f"不支持的加载器 {loader!r}（可选：{list(_LOADER_INPUT)}）")

    graph: dict[str, Any] = {
        "3": {
            "class_type": loader,
            "inputs": {_LOADER_INPUT[loader]: str(model.get("model_path", ""))},
        },
    }
    model_src: list[Any] = ["3", 0]
    if spec.get("freeu", True):
        graph["20"] = {
            "class_type": "FreeU_V2",
            "inputs": {"model": ["3", 0], **{k: float(spec.get(k, v)) for k, v in _FREEU_DEFAULTS.items()}},
        }
        model_src = ["20", 0]

    graph.update(
        {
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}", "clip": ["3", 1]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{negative}}", "clip": ["3", 1]}},
            "6": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": "{{width}}", "height": "{{height}}", "batch_size": 1},
            },
        }
    )

    positive: list[Any] = ["4", 0]
    if regions:
        width = int(spec.get("width", 512))
        height = int(spec.get("height", 768))
        left = width // 2
        strength = float(spec.get("region_strength", 0.75))  # 0.75 实测：人物清晰且保留场景光照
        graph["30"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt2}}", "clip": ["3", 1]}}
        graph["32"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt3}}", "clip": ["3", 1]}}
        graph["31"] = {
            "class_type": "ConditioningSetArea",
            "inputs": {"conditioning": ["30", 0], "width": left, "height": height, "x": 0, "y": 0,
                       "strength": strength},
        }
        graph["33"] = {
            "class_type": "ConditioningSetArea",
            "inputs": {"conditioning": ["32", 0], "width": width - left, "height": height,
                       "x": left, "y": 0, "strength": strength},
        }
        graph["34"] = {"class_type": "ConditioningCombine",
                       "inputs": {"conditioning_1": ["4", 0], "conditioning_2": ["31", 0]}}
        graph["35"] = {"class_type": "ConditioningCombine",
                       "inputs": {"conditioning_1": ["34", 0], "conditioning_2": ["33", 0]}}
        positive = ["35", 0]

    graph.update(
        {
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "model": model_src,
                    "seed": "{{seed}}",
                    "steps": int(spec.get("steps", 26)),
                    "cfg": float(spec.get("cfg", 7.0)),
                    "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
                    "scheduler": str(spec.get("scheduler", "karras")),
                    "positive": positive,
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                    "denoise": 1.0,
                },
            },
            "8": {
                "class_type": "LatentUpscaleBy",
                "inputs": {
                    "samples": ["7", 0],
                    "upscale_method": "nearest-exact",
                    "scale_by": float(spec.get("upscale_by", 1.5)),
                },
            },
            "9": {
                "class_type": "KSampler",
                "inputs": {
                    "model": model_src,
                    "seed": "{{seed}}",
                    "steps": int(spec.get("hires_steps", 12)),
                    "cfg": float(spec.get("cfg", 7.0)),
                    "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
                    "scheduler": str(spec.get("scheduler", "karras")),
                    "positive": positive,
                    "negative": ["5", 0],
                    "latent_image": ["8", 0],
                    "denoise": float(spec.get("hires_denoise", 0.5)),
                },
            },
            "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 2]}},
        }
    )
    image_src: list[Any] = ["10", 0]
    if spec.get("face_detail") or spec.get("hand_detail"):
        image_src = _add_face_detail(graph, spec, image_src, model_src, positive)
    graph["11"] = {"class_type": "PreviewImage", "inputs": {"images": image_src}}
    return graph


BUILDERS = {
    "txt2img": build_txt2img,
    "hires": build_hires,
    "hires_regions": lambda spec: build_hires(spec, regions=True),
}
