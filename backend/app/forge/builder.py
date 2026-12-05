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


def build_dynamic_mask(spec: dict[str, Any]) -> dict[str, Any]:
    """P10：动态人物 mask 的双人锁脸工作流（两段采样）。

    P8 的结论：单张图锁两张脸失败不是模型不行，是**结构**——
    ① IP-Adapter 是模型级条件，两组参考串在一条 MODEL 链上会互相稀释；
    ② 固定左右半幅的 attn_mask 会切碎跨越中线的人物。

    这个模式把两件事都换掉：

    - **每人一块 mask**：用人物检测框（yolov8n.pt，person 类）框出每个人，
      按画面**从左到右**排序（ImpactSEGSOrderedFilter target="x1"），
      再按序号取（ImpactSEGSPicker，1-based），所以「左边的人 → 第一张参考图」是确定的，
      不靠检测返回顺序。mask 跟着人走，不会像固定半幅那样把人切开。
    - **区域条件而非 attn_mask**：每人一张参考图走 IPAdapterRegionalConditioning，
      它同时做两件事——文本 conditioning 按该人的 mask 加权、IP-Adapter 的注意力也只在该人区域内
      （每张参考图带自己的 attn_mask，IPAdapterFromParams 逐张应用）。
      这是 IP-Adapter 插件为「每区域一张参考图」准备的结构。

    阶段 1 仍是左右分栏区域采样（P4.9 验证：单条 conditioning 写两个角色只会画一个），
    先把两个人都画出来；第二段再以阶段 1 的高清 latent 为基础低强度重采样，只换脸不动构图。

    节点图：
      阶段 1（同 hires_regions）：3 Loader → 20 FreeU → 7 KSampler → 8 放大 → 9 KSampler → 10 解码 → 12 预览
      检测：40 UltralyticsDetectorProvider → 41 BboxDetectorSEGS → 42 按 person 过滤 → 43 按 x1 排序
      分人：44/45 ImpactSEGSPicker → 46/47 SegsToCombinedMask
      锁脸：48/49 LoadImage(参考图) → 50 IPAdapterUnifiedLoader
            51/52 IPAdapterRegionalConditioning（各自的 image + mask + 自己的区域文本）
            53 IPAdapterCombineParams → 54 IPAdapterFromParams
      重采样：55/56 ConditioningCombine → 57 KSampler(低 denoise) → 58 VAEDecode → 59 预览
    """
    model = spec.get("model") or {}
    loader = str(model.get("loader", "CheckpointLoaderSimple"))
    if loader not in _LOADER_INPUT:
        raise ValueError(f"不支持的加载器 {loader!r}（可选：{list(_LOADER_INPUT)}）")

    refs = [str(r) for r in (spec.get("char_refs") or []) if r]
    if len(refs) != 2:
        raise ValueError(
            f"dynamic_mask 需要恰好 2 张角色参考图（左右各一），收到 {len(refs)} 张"
        )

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

    width = int(spec.get("width", 512))
    height = int(spec.get("height", 768))
    left = width // 2
    strength = float(spec.get("region_strength", 0.75))

    graph.update(
        {
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}", "clip": ["3", 1]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{negative}}", "clip": ["3", 1]}},
            "6": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": "{{width}}", "height": "{{height}}", "batch_size": 1},
            },
            # 角色 1 在左半、角色 2 在右半（与 hires_regions 同一套约定）
            "30": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt2}}", "clip": ["3", 1]}},
            "32": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt3}}", "clip": ["3", 1]}},
            "31": {
                "class_type": "ConditioningSetArea",
                "inputs": {"conditioning": ["30", 0], "width": left, "height": height, "x": 0, "y": 0,
                           "strength": strength},
            },
            "33": {
                "class_type": "ConditioningSetArea",
                "inputs": {"conditioning": ["32", 0], "width": width - left, "height": height,
                           "x": left, "y": 0, "strength": strength},
            },
            "34": {
                "class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": ["4", 0], "conditioning_2": ["31", 0]},
            },
            "35": {
                "class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": ["34", 0], "conditioning_2": ["33", 0]},
            },
        }
    )

    # ---- 阶段 1：区域采样出基础图（两个人都要在） ----
    graph.update(
        {
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "model": model_src, "seed": "{{seed}}",
                    "steps": int(spec.get("steps", 26)), "cfg": float(spec.get("cfg", 7.0)),
                    "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
                    "scheduler": str(spec.get("scheduler", "karras")),
                    "positive": ["35", 0], "negative": ["5", 0],
                    "latent_image": ["6", 0], "denoise": 1.0,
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
                    "model": model_src, "seed": "{{seed}}",
                    "steps": int(spec.get("hires_steps", 12)), "cfg": float(spec.get("cfg", 7.0)),
                    "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
                    "scheduler": str(spec.get("scheduler", "karras")),
                    "positive": ["35", 0], "negative": ["5", 0],
                    "latent_image": ["8", 0],
                    "denoise": float(spec.get("hires_denoise", 0.5)),
                },
            },
            "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 2]}},
            "12": {"class_type": "PreviewImage", "inputs": {"images": ["10", 0]}},
        }
    )

    # ---- 检测：框出每个人，按画面从左到右排序 ----
    graph["40"] = {
        "class_type": "UltralyticsDetectorProvider",
        "inputs": {"model_name": str(spec.get("detector", "bbox/yolov8n.pt"))},
    }
    graph["41"] = {
        "class_type": "BboxDetectorSEGS",
        "inputs": {
            "bbox_detector": ["40", 0],
            "image": ["10", 0],
            "threshold": float(spec.get("detector_threshold", 0.5)),
            "dilation": int(spec.get("detector_dilation", 10)),
            "crop_factor": float(spec.get("detector_crop_factor", 3.0)),
            "drop_size": int(spec.get("detector_drop_size", 10)),
            "labels": "all",
        },
    }
    graph["42"] = {
        "class_type": "ImpactSEGSLabelFilter",
        "inputs": {"segs": ["41", 0], "preset": "all", "labels": str(spec.get("detector_label", "person"))},
    }
    graph["43"] = {
        "class_type": "ImpactSEGSOrderedFilter",
        "inputs": {
            "segs": ["42", 0],
            "target": "x1",   # 按左边框排序 = 按画面从左到右
            "order": False,   # 升序：最左边的人排第一
            "take_start": 0,
            "take_count": len(refs),
        },
    }
    # 每人一格：picker 的 picks 是 1-based；越界会静默跳过（检测不到第二个人时不会炸）
    pick_ids = []
    mask_ids = []
    for i in range(len(refs)):
        pick_id = str(44 + i * 2)
        mask_id = str(45 + i * 2)
        graph[pick_id] = {
            "class_type": "ImpactSEGSPicker",
            "inputs": {"picks": str(i + 1), "segs": ["43", 0]},
        }
        graph[mask_id] = {
            "class_type": "SegsToCombinedMask",
            "inputs": {"segs": [pick_id, 0]},
        }
        pick_ids.append(pick_id)
        mask_ids.append(mask_id)

    # ---- 锁脸：每人一张参考图 + 自己的 mask ----
    ref_ids = []
    for i, ref in enumerate(refs):
        rid = str(48 + i)
        graph[rid] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        ref_ids.append(rid)

    graph["50"] = {
        "class_type": "IPAdapterUnifiedLoader",
        "inputs": {
            "model": model_src,
            "preset": str(spec.get("ipadapter_preset", "PLUS FACE (portraits)")),
        },
    }
    # 区域文本：角色 1 用左半那条（节点 31），角色 2 用右半那条（节点 33）
    area_nodes = ["31", "33"]
    regional_ids = []
    for i in range(len(refs)):
        rid = str(51 + i)
        graph[rid] = {
            "class_type": "IPAdapterRegionalConditioning",
            "inputs": {
                "image": [ref_ids[i], 0],
                "mask": [mask_ids[i], 0],
                # P14：image_weight 0.85→0.65、weight_type linear→style transfer——
                # 0.85+linear 会把参考图的画风（厚涂/配色）连脸一起推进镜头，盖掉项目日系风；
                # style transfer 只取参考图的结构/五官，画风交给项目 style_tags，锁脸不再「像别人」。
                # 注意：本节点 weight_type 合法枚举只有 ["linear","style transfer"]（无 composition）。
                "image_weight": float(spec.get("lock_image_weight", 0.65)),
                "prompt_weight": float(spec.get("lock_prompt_weight", 1.0)),
                "weight_type": str(spec.get("lock_weight_type", "style transfer")),
                "start_at": float(spec.get("lock_start_at", 0.0)),
                "end_at": float(spec.get("lock_end_at", 1.0)),
                "positive": [area_nodes[i], 0],
                "negative": ["5", 0],
            },
        }
        regional_ids.append(rid)

    graph["53"] = {
        "class_type": "IPAdapterCombineParams",
        "inputs": {"params_1": [regional_ids[0], 0], "params_2": [regional_ids[1], 0]},
    }
    graph["54"] = {
        "class_type": "IPAdapterFromParams",
        "inputs": {
            "model": ["50", 0],
            "ipadapter": ["50", 1],
            "ipadapter_params": ["53", 0],
            "combine_embeds": str(spec.get("lock_combine_embeds", "concat")),
            "embeds_scaling": str(spec.get("lock_embeds_scaling", "V only")),
        },
    }
    # 全局提示词（画面/画风）+ 每个人的区域条件（各自只在自己那块 mask 里生效）
    graph["55"] = {
        "class_type": "ConditioningCombine",
        "inputs": {"conditioning_1": ["4", 0], "conditioning_2": [regional_ids[0], 1]},
    }
    graph["56"] = {
        "class_type": "ConditioningCombine",
        "inputs": {"conditioning_1": ["55", 0], "conditioning_2": [regional_ids[1], 1]},
    }

    # ---- 阶段 2：低强度重采样，只换脸 ----
    graph["57"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["54", 0],
            "seed": "{{seed}}",
            "steps": int(spec.get("lock_steps", 26)),
            "cfg": float(spec.get("lock_cfg", spec.get("cfg", 7.0))),
            "sampler_name": str(spec.get("sampler", "dpmpp_2m")),
            "scheduler": str(spec.get("scheduler", "karras")),
            "positive": ["56", 0],
            "negative": ["5", 0],
            "latent_image": ["9", 0],
            "denoise": float(spec.get("lock_denoise", 0.4)),
        },
    }
    graph["58"] = {"class_type": "VAEDecode", "inputs": {"samples": ["57", 0], "vae": ["3", 2]}}
    graph["59"] = {"class_type": "PreviewImage", "inputs": {"images": ["58", 0]}}
    return graph


BUILDERS = {
    "txt2img": build_txt2img,
    "hires": build_hires,
    "hires_regions": lambda spec: build_hires(spec, regions=True),
    "dynamic_mask": build_dynamic_mask,
}
