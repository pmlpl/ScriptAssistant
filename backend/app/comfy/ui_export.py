"""API 格式节点图 → ComfyUI 界面（UI）工作流 JSON。

为什么要这一步：`/prompt` 提交用 API 格式（`{"3": {class_type, inputs}}`），ComfyUI 后端认；
但桌面端编辑器「打开工作流」只认 UI 格式（`nodes[]` + `links[]` + 每个节点的 pos/widgets_values），
直接喂 API JSON 会抛 `TypeError: e is not iterable`（详见 docs/06）。本模块只做格式转换，
不改变执行链路——出图仍然走 API 格式。

转换规则（对齐前端 1.59 的序列化约定）：
  - 连线值 `[源节点, 槽位]` → node.inputs（只放 socket，不含 widget）+ links 数组
  - 其余输入 → node.widgets_values，按 /object_info 的 required→optional 顺序排列
  - INT 带 `control_after_generate` 的（KSampler.seed）额外追加一个 "fixed" 控制值
  - `{{seed}}/{{width}}/{{height}}` 替换成真实数字（INT widget 不能吃字符串）
"""
from __future__ import annotations

import re
import uuid
from typing import Any

from app.comfy.validator import validate_workflow

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
# 前端对名字是 seed/noise_seed 的 widget 无条件补一个「生成后控制」下拉（不看 object_info 的
# control_after_generate 标志）——FaceDetailer 就是这种：不补会把后面所有 widget 值顶错位。
_SEED_NAMES = {"seed", "noise_seed"}
# 数值占位符兜底：导出的是可编辑模板，seed/宽高必须给具体值，否则 INT widget 拿到字符串
_DEFAULT_NUMERIC = {"seed": 1, "width": 832, "height": 1216}


def to_ui_workflow(
    graph: dict[str, Any],
    object_info: dict[str, Any],
    *,
    numeric: dict[str, int | float] | None = None,
) -> dict[str, Any]:
    """把 API 图转成 UI 工作流；图不合法（节点缺失/连线越界）直接 ValueError。"""
    nums = {**_DEFAULT_NUMERIC, **(numeric or {})}
    resolved = _resolve_numeric(graph, nums)
    errors = validate_workflow(resolved, object_info)
    if errors:
        raise ValueError("工作流不合法，无法导出：" + "；".join(errors[:5]))

    id_map = _node_ids(graph)
    sockets: dict[str, list[str]] = {}
    widgets: dict[str, list[Any]] = {}
    for key, node in graph.items():
        cls = node["class_type"]
        in_spec = (object_info[cls].get("input") or {})
        sock_names: list[str] = []
        values: list[Any] = []
        for group in ("required", "optional"):
            for name, pspec in (in_spec.get(group) or {}).items():
                ptype = pspec[0] if pspec else None
                opts = pspec[1] if len(pspec) > 1 and isinstance(pspec[1], dict) else {}
                value = (node.get("inputs") or {}).get(name, _MISSING)
                if _is_socket(ptype, opts, value):
                    sock_names.append(name)
                    continue
                if value is _MISSING:
                    value = _widget_default(ptype, opts)
                    if value is _MISSING:
                        continue
                values.append(_resolve_value(value, nums))
                if _needs_control(name, opts):
                    values.append("fixed")
        sockets[key] = sock_names
        widgets[key] = values

    # 连线编号：先收集 target，再回填输出侧的 links
    links: list[list[Any]] = []
    node_links: dict[str, dict[str, int]] = {}
    for key, node in graph.items():
        node_links[key] = {}
        for name in sockets[key]:
            value = (node.get("inputs") or {}).get(name)
            if not _is_link(value):
                continue
            src_key, slot = str(value[0]), int(value[1])
            src_cls = graph[src_key]["class_type"]
            src_type = object_info[src_cls]["output"][slot]
            link_id = len(links) + 1
            links.append([link_id, id_map[src_key], slot, id_map[key], sockets[key].index(name), src_type])
            node_links[key][name] = link_id

    depths = _depths(graph)
    rows: dict[int, int] = {}
    nodes: list[dict[str, Any]] = []
    out_links: dict[str, list[int]] = {key: [] for key in graph}
    for link in links:
        out_links[_key_of(id_map, link[1])].append(link[0])

    ordered = sorted(graph, key=lambda k: (depths[k], id_map[k]))
    for order, key in enumerate(ordered):
        node = graph[key]
        cls = node["class_type"]
        spec = object_info[cls]
        nodes.append(
            {
                "id": id_map[key],
                "type": cls,
                "pos": [depths[key] * 460, rows.get(depths[key], 0) * 300],
                "size": [380, max(120, 80 + 26 * len(widgets[key]))],
                "flags": {},
                "order": order,
                "mode": 0,
                "inputs": [
                    {"name": name, "type": _input_type(spec, name), "link": node_links[key].get(name)}
                    for name in sockets[key]
                ],
                "outputs": [
                    {
                        "name": _output_name(spec, i),
                        "type": otype,
                        "links": out_links[key],
                        "slot_index": i,
                    }
                    for i, otype in enumerate(spec.get("output") or [])
                ],
                "properties": {"Node name for S&R": cls},
                "widgets_values": widgets[key],
            }
        )
        rows[depths[key]] = rows.get(depths[key], 0) + 1

    return {
        "id": str(uuid.uuid4()),
        "revision": 0,
        "last_node_id": max(id_map.values(), default=0),
        "last_link_id": len(links),
        "nodes": nodes,
        "links": links,
        "groups": [],
        "config": {},
        "extra": {"ds": {"scale": 1, "offset": [0, 0]}},
        "version": 0.4,
    }


_MISSING = object()


def _is_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], (str, int))
        and isinstance(value[1], int)
        and str(value[0]) != ""
    )


def _is_socket(ptype: Any, opts: dict[str, Any], value: Any) -> bool:
    if opts.get("forceInput"):
        return True
    if _is_link(value):
        return True
    if isinstance(ptype, list):
        return False
    return str(ptype).upper() not in _WIDGET_TYPES


def _widget_default(ptype: Any, opts: dict[str, Any]) -> Any:
    if "default" in opts:
        return opts["default"]
    if isinstance(ptype, list) and ptype:
        return ptype[0]
    return _MISSING


def _needs_control(name: str, opts: dict[str, Any]) -> bool:
    """seed 类输入要跟一个「生成后控制」值；显式 false 时前端也不加。"""
    flag = opts.get("control_after_generate")
    if flag is False:
        return False
    return bool(flag) or name in _SEED_NAMES


def _resolve_numeric(workflow: dict[str, Any], nums: dict[str, Any]) -> dict[str, Any]:
    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, str):
            m = _PLACEHOLDER.fullmatch(node.strip())
            if m and m.group(1) in _DEFAULT_NUMERIC:
                return nums[m.group(1)]
        return node

    return walk(workflow)


def _resolve_value(value: Any, nums: dict[str, Any]) -> Any:
    if isinstance(value, str):
        m = _PLACEHOLDER.fullmatch(value.strip())
        if m and m.group(1) in _DEFAULT_NUMERIC:
            return nums[m.group(1)]
    return value


def _node_ids(graph: dict[str, Any]) -> dict[str, int]:
    """节点 id 一律转 int（UI 格式要求）；非数字 id 顺延分配。"""
    id_map: dict[str, int] = {}
    next_id = 1
    for key in graph:
        if str(key).isdigit():
            id_map[str(key)] = int(key)
            next_id = max(next_id, int(key) + 1)
    for key in graph:
        if str(key) not in id_map:
            id_map[str(key)] = next_id
            next_id += 1
    return id_map


def _key_of(id_map: dict[str, int], node_id: int) -> str:
    return next(k for k, v in id_map.items() if v == node_id)


def _depths(graph: dict[str, Any]) -> dict[str, int]:
    """依赖深度（无入边=0），同时检测环。"""
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def depth(key: str) -> int:
        if key in memo:
            return memo[key]
        if key in visiting:
            raise ValueError(f"工作流存在环：{key}")
        visiting.add(key)
        parents = [
            str(v[0])
            for v in (graph[key].get("inputs") or {}).values()
            if _is_link(v) and str(v[0]) in graph
        ]
        memo[key] = 0 if not parents else 1 + max(depth(p) for p in parents)
        visiting.discard(key)
        return memo[key]

    return {key: depth(key) for key in graph}


def _input_type(spec: dict[str, Any], name: str) -> Any:
    for group in ("required", "optional"):
        pspec = (spec.get("input") or {}).get(group, {}).get(name)
        if pspec:
            ptype = pspec[0]
            return "COMBO" if isinstance(ptype, list) else ptype
    return "*"


def _output_name(spec: dict[str, Any], index: int) -> str:
    names = spec.get("output_name") or []
    if index < len(names):
        return str(names[index])
    return str((spec.get("output") or [])[index])
