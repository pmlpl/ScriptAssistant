"""P9 环境探查（只读）：ComfyUI 的模型清单、节点目录、图结构摘要。

事实源只有 /object_info 与 /system_stats 的实机返回值：

- ComfyUI 对**不存在的节点**也返回 200 + 空对象 `{}`，所以「节点在不在」只能看返回体有没有内容；
- 模型清单从各 Loader 节点的**枚举**里取，比 /models/{folder} 可靠——
  `ultralytics/bbox` 这种子目录根本没有对应端点（404），而枚举里一定有。
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

# 目录 key → (加载节点 class_type, 该节点的模型名输入, 中文标签)
MODEL_SLOTS: list[tuple[str, str, str, str]] = [
    ("checkpoints", "CheckpointLoaderSimple", "ckpt_name", "底模 checkpoint"),
    ("diffusers", "DiffusersLoader", "model_path", "diffusers 目录模型"),
    ("loras", "LoraLoader", "lora_name", "LoRA"),
    ("vae", "VAELoader", "vae_name", "VAE"),
    ("unet", "UNETLoader", "unet_name", "UNet（Flux/SD3 用）"),
    ("upscale_models", "UpscaleModelLoader", "model_name", "放大模型"),
    ("ipadapter", "IPAdapterModelLoader", "ipadapter_file", "IP-Adapter 权重"),
    ("clip_vision", "CLIPVisionLoader", "clip_name", "CLIP Vision 编码器"),
    ("controlnet", "ControlNetLoader", "control_net_name", "ControlNet"),
    ("ultralytics_bbox", "UltralyticsDetectorProvider", "model_name", "检测模型（bbox）"),
    ("style_models", "StyleModelLoader", "style_model_name", "风格模型"),
]

# 通用 COCO 检测模型（COCO 80 类含 person）：文件名形如 yolov8n.pt
_GENERIC_YOLO = re.compile(r"^yolov8[nsmlx]\.pt$")
_LITERAL_MAX = 120


def enum_options(pspec: Any) -> list[str] | None:
    """从 /object_info 的输入规格里取出下拉可选项；取不到返回 None。

    两种形状都见过：
      经典枚举    [["a.pt", "b.pt"]]
      COMBO 枚举  ["COMBO", {"multiselect": false, "options": []}]
    """
    if not isinstance(pspec, list) or not pspec:
        return None
    ptype = pspec[0]
    if isinstance(ptype, list):
        return [str(x) for x in ptype]
    if ptype == "COMBO":
        opts = pspec[1] if len(pspec) > 1 and isinstance(pspec[1], dict) else {}
        options = opts.get("options")
        if isinstance(options, list):
            return [str(x) for x in options]
    return None


def model_inventory(object_info: dict[str, Any]) -> dict[str, list[str]]:
    """各 Loader 节点的枚举 → {目录 key: [模型名]}。

    节点不存在（没装那个扩展）或输入名不对的，整项跳过，不猜。
    """
    models: dict[str, list[str]] = {}
    for key, cls, input_name, _label in MODEL_SLOTS:
        spec = object_info.get(cls)
        if not isinstance(spec, dict):
            continue
        inputs = spec.get("input") or {}
        pspec = (inputs.get("required") or {}).get(input_name)
        if pspec is None:
            pspec = (inputs.get("optional") or {}).get(input_name)
        models[key] = enum_options(pspec) or []
    return models


def has_person_model(bbox_models: list[str]) -> bool:
    """判断检测模型里有没有能框「人」的。

    规则：文件名含 person，或通用 COCO 模型（yolov8n.pt 之类，COCO 80 类含 person）。
    face_/hand_ 前缀的专用模型不算——它们只框脸/手。
    """
    for item in bbox_models:
        name = str(item).split("/")[-1].lower()
        if "person" in name:
            return True
        if _GENERIC_YOLO.match(name):
            return True
    return False


def node_spec(class_type: str, spec: dict[str, Any]) -> dict[str, Any]:
    """一个节点的精简规格：必填/可选输入名 + 输出名。"""
    inputs = spec.get("input") or {}
    required = list((inputs.get("required") or {}).keys())
    optional = list((inputs.get("optional") or {}).keys())
    return {
        "class_type": class_type,
        "display_name": spec.get("display_name") or class_type,
        "category": spec.get("category") or "",
        "required": required,
        "optional": optional,
        "outputs": list(spec.get("output") or []),
        "output_node": bool(spec.get("output_node")),
    }


def node_catalog(
    object_info: dict[str, Any], keyword: str | None = None, limit: int = 25
) -> dict[str, Any]:
    """节点目录：不传关键词只给分类统计，传关键词给命中节点清单。

    实机有 1300+ 个节点，全量塞进上下文会撑爆，所以默认只给统计。
    """
    total = len(object_info)
    if not keyword:
        counts = Counter(
            str(spec.get("category") or "未分类")
            for spec in object_info.values()
            if isinstance(spec, dict)
        )
        return {
            "total_nodes": total,
            "categories": [
                {"category": cat, "count": n}
                for cat, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:40]
            ],
            "hint": "节点太多，请传 keyword（如 mask / detector / ipadapter / regional）缩小范围",
        }

    kw = keyword.strip().lower()
    hits: list[dict[str, Any]] = []
    for class_type, spec in object_info.items():
        if not isinstance(spec, dict):
            continue
        haystack = " ".join(
            [
                class_type,
                str(spec.get("display_name") or ""),
                str(spec.get("category") or ""),
            ]
        ).lower()
        if kw not in haystack:
            continue
        hits.append(node_spec(class_type, spec))
        if len(hits) >= max(1, int(limit or 25)):
            break
    return {
        "total_nodes": total,
        "keyword": keyword,
        "matched": len(hits),
        "nodes": hits,
    }


# ---- 图结构摘要 ----

_STRUCTURE_MARKERS: list[tuple[str, str, str]] = [
    # (class_type, 标签, 结构说明)
    ("ConditioningSetArea", "区域条件", "左右分栏区域采样（ConditioningSetArea）"),
    ("ConditioningCombine", "区域条件合并", "区域条件合并（ConditioningCombine）"),
    ("LatentUpscaleBy", "潜空间放大", "潜空间放大（LatentUpscaleBy）"),
    ("ImageUpscaleWithModel", "模型放大", "模型放大（ImageUpscaleWithModel）"),
    ("FaceDetailer", "修脸段", "FaceDetailer 修脸"),
    ("IPAdapterAdvanced", "IP-Adapter 条件", "IP-Adapter 条件（IPAdapterAdvanced）"),
    ("IPAdapterRegionalConditioning", "IP-Adapter 区域条件", "IP-Adapter 区域条件"),
    ("BboxDetectorCombined_v2", "bbox 检测", "bbox 检测出 mask（BboxDetectorCombined_v2）"),
    ("UltralyticsDetectorProvider", "检测模型", "YOLO 检测模型提供"),
    ("FreeU_V2", "FreeU", "FreeU_V2 采样加速"),
]


def _is_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
    )


def _literal(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _LITERAL_MAX:
        return value[:_LITERAL_MAX] + "…"
    if isinstance(value, list) and len(value) > 8:
        return value[:8] + ["…"]
    return value


def graph_summary(graph: dict[str, Any] | None, node_id: str | None = None) -> dict[str, Any]:
    """节点图的结构摘要：id / class_type / 输入来源（连线 or 字面值）。

    刻意不返回全量 JSON——一份 hires_regions 图有 20+ 节点，全量进上下文会挤掉对话。
    要看某个节点的具体参数，用 node_id 单查。
    """
    nodes = graph or {}
    classes = {
        str(n.get("class_type")) for n in nodes.values() if isinstance(n, dict)
    }

    if node_id is not None:
        nid = str(node_id)
        node = nodes.get(nid)
        if not isinstance(node, dict):
            return {
                "error": f"图里没有节点 {nid}",
                "available_ids": sorted(nodes.keys(), key=lambda x: (len(x), x)),
            }
        upstream: list[str] = []
        consumers: list[str] = []
        for other_id, other in nodes.items():
            if not isinstance(other, dict):
                continue
            for value in (other.get("inputs") or {}).values():
                if _is_link(value) and value[0] == nid:
                    consumers.append(other_id)
        for value in (node.get("inputs") or {}).values():
            if _is_link(value):
                upstream.append(value[0])
        return {
            "node": {
                "id": nid,
                "class_type": node.get("class_type"),
                "inputs": {
                    k: ({"from_node": v[0], "from_slot": v[1]} if _is_link(v) else _literal(v))
                    for k, v in (node.get("inputs") or {}).items()
                },
            },
            "upstream_nodes": upstream,
            "consumers": consumers,
        }

    summary_nodes: list[dict[str, Any]] = []
    for nid, node in nodes.items():
        if not isinstance(node, dict):
            continue
        linked: dict[str, Any] = {}
        values: dict[str, Any] = {}
        for name, value in (node.get("inputs") or {}).items():
            if _is_link(value):
                linked[name] = {"from_node": value[0], "from_slot": value[1]}
            else:
                values[name] = _literal(value)
        summary_nodes.append(
            {
                "id": str(nid),
                "class_type": node.get("class_type"),
                "linked": linked,
                "values": values,
            }
        )

    structure: list[str] = []
    for class_type, label, desc in _STRUCTURE_MARKERS:
        if class_type in classes:
            structure.append(desc)
    image_loaders = sum(1 for n in nodes.values() if isinstance(n, dict)
                        and n.get("class_type") == "LoadImage")
    if image_loaders:
        structure.append(f"LoadImage ×{image_loaders}（参考图/输入图）")
    samplers = sum(1 for n in nodes.values() if isinstance(n, dict)
                   and str(n.get("class_type", "")).startswith("KSampler"))
    if samplers:
        structure.append(f"采样节点 ×{samplers}")

    return {
        "node_count": len(summary_nodes),
        "nodes": summary_nodes,
        "structure": structure,
    }


__all__ = [
    "MODEL_SLOTS",
    "enum_options",
    "graph_summary",
    "has_person_model",
    "model_inventory",
    "node_catalog",
    "node_spec",
]
