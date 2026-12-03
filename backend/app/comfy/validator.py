"""对照 /object_info 校验 API 格式工作流——不合法不出手。

校验四类：
  1. 节点存在：class_type 必须在 object_info 里（含自定义节点，以实机为准）
  2. 必填项：required 输入一个不能少
  3. 连线合法：[源节点, 槽位] 的源存在、槽位不越界、类型匹配（MODEL/CLIP/VAE/LATENT/…）
  4. 枚举值：下拉类输入（sampler_name / ckpt_name / model_path…）必须在实机清单里
外加密度的 INT/FLOAT/BOOLEAN/STRING 类型与范围检查。
"""
from __future__ import annotations

from typing import Any


def validate_workflow(workflow: dict[str, Any], object_info: dict[str, Any]) -> list[str]:
    """返回错误列表；空列表 = 合法。"""
    errors: list[str] = []
    if not isinstance(workflow, dict) or not workflow:
        return ["工作流为空或不是节点字典"]

    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            errors.append(f"[{node_id}] 节点不是字典")
            continue
        cls = node.get("class_type")
        spec = object_info.get(cls) if isinstance(cls, str) else None
        if spec is None:
            errors.append(f"[{node_id}] 未知节点 {cls!r}（不在 /object_info）")
            continue
        inputs = node.get("inputs") or {}
        in_spec = spec.get("input") or {}
        required: dict[str, Any] = in_spec.get("required") or {}
        optional: dict[str, Any] = in_spec.get("optional") or {}

        for name in required:
            if name not in inputs:
                errors.append(f"[{node_id}] {cls} 缺必填输入 {name!r}")

        for name, value in inputs.items():
            pspec = required.get(name) or optional.get(name)
            if pspec is None:
                errors.append(f"[{node_id}] {cls} 无此输入 {name!r}")
                continue
            errors.extend(_check_value(workflow, object_info, node_id, cls, name, value, pspec))
    return errors


def _check_value(
    workflow: dict[str, Any],
    object_info: dict[str, Any],
    node_id: str,
    cls: str,
    name: str,
    value: Any,
    pspec: list[Any],
) -> list[str]:
    ptype = pspec[0]
    opts = pspec[1] if len(pspec) > 1 and isinstance(pspec[1], dict) else {}

    # 连线：[源节点 id, 槽位]
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
        src_id, slot = value
        src = workflow.get(src_id)
        if not isinstance(src, dict):
            return [f"[{node_id}] {name} 连到不存在的节点 {src_id!r}"]
        src_cls = src.get("class_type")
        src_spec = object_info.get(src_cls) if isinstance(src_cls, str) else None
        if src_spec is None:
            return [f"[{node_id}] {name} 源节点 {src_id} 类型未知 {src_cls!r}"]
        outs: list[Any] = src_spec.get("output") or []
        if slot < 0 or slot >= len(outs):
            return [f"[{node_id}] {name} 连线槽位 {slot} 越界（{src_cls} 只有 {len(outs)} 个输出）"]
        if outs[slot] != ptype:
            return [
                f"[{node_id}] {name} 类型不匹配：需要 {ptype}，{src_cls}[{slot}] 输出 {outs[slot]}"
            ]
        return []

    # 枚举下拉
    if isinstance(ptype, list):
        if value not in ptype:
            hint = "实机无任何可选项（模型未下载？）" if not ptype else f"可选 {len(ptype)} 项"
            return [f"[{node_id}] {cls}.{name} 枚举值 {value!r} 不在清单（{hint}）"]
        return []

    # COMBO 枚举（新版 ComfyUI 的下拉形状：["COMBO", {"options": [...]}]）
    if ptype == "COMBO":
        options = opts.get("options")
        if isinstance(options, list) and value not in options:
            hint = "实机无任何可选项（模型未下载？）" if not options else f"可选 {len(options)} 项"
            return [f"[{node_id}] {cls}.{name} 枚举值 {value!r} 不在清单（{hint}）"]
        return []

    # 基础类型
    kind = ptype.upper() if isinstance(ptype, str) else ""
    if kind == "INT":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"[{node_id}] {cls}.{name} 需要 INT，得到 {type(value).__name__}"]
    elif kind == "FLOAT":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"[{node_id}] {cls}.{name} 需要 FLOAT，得到 {type(value).__name__}"]
    elif kind == "STRING":
        if not isinstance(value, str):
            return [f"[{node_id}] {cls}.{name} 需要 STRING，得到 {type(value).__name__}"]
    elif kind == "BOOLEAN":
        if not isinstance(value, bool):
            return [f"[{node_id}] {cls}.{name} 需要 BOOLEAN，得到 {type(value).__name__}"]
    else:
        return []  # 自定义类型（COMBO 之外的）只做连线校验，这里放行

    if kind in ("INT", "FLOAT") and not isinstance(value, bool):
        lo, hi = opts.get("min"), opts.get("max")
        if lo is not None and value < lo:
            return [f"[{node_id}] {cls}.{name}={value} 低于最小值 {lo}"]
        if hi is not None and value > hi:
            return [f"[{node_id}] {cls}.{name}={value} 高于最大值 {hi}"]
        if kind == "INT" and opts.get("step") and lo is not None:
            if (value - lo) % opts["step"] != 0:
                return [f"[{node_id}] {cls}.{name}={value} 不符合步长 {opts['step']}"]
    return []
