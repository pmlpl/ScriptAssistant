"""P9 助手自主决策层：B1 环境探查 / B3 读工作流 / B4 节点目录 / B5 提交自构图。

分工：
- `app/comfy/inspect.py` 只做 ComfyUI 协议层的只读事实（模型枚举 / 节点目录 / 图摘要）；
- 本模块做业务编排：把实机事实和项目数据合成助手能直接用的答案，并给可写动作套护栏。

护栏（B5 一次提交算一轮，复用 chat_service 的 MAX_TOOL_ROUNDS / MAX_GENERATIONS_PER_TURN）：
1. 只新建工作流资产，绝不原地改 active 模板；
2. 提交前用 app/comfy/validator.py 对照实机 /object_info 校验；
3. 节点白名单：class_type 必须已加载；
4. 失败必须把 ComfyUI 的 node_errors 原样带回去。
"""
from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.comfy.client import ComfyError
from app.comfy.inspect import (
    graph_summary,
    has_person_model,
    model_inventory,
    node_catalog,
)
from app.comfy.templates import list_templates, load_template
from app.comfy.validator import validate_workflow
from app.models.tables import Asset, Project

MAX_GRAPH_NODES = 120  # 单张自构图的上限：防跑飞，也防上下文爆炸
_CHAR_REF_RE = re.compile(r"^char_(\d+)_(\d+)\.png$")


# ---------------------------------------------------------------- 公共小工具

def _node_packs() -> list[str]:
    """已装节点包目录名（ComfyUI 只在启动时扫 custom_nodes，所以以磁盘为准）。"""
    from app.config import settings

    if not settings.comfyui_dir:
        return []
    root = Path(settings.comfyui_dir) / "custom_nodes"
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("__"))


def _spec_fields(spec: dict[str, Any] | None) -> dict[str, Any]:
    spec = spec or {}
    model = spec.get("model") or {}
    return {
        "model": model.get("model_path") or model.get("model_id"),
        "width": spec.get("width"),
        "height": spec.get("height"),
        "steps": spec.get("steps"),
        "cfg": spec.get("cfg"),
        "sampler": spec.get("sampler"),
        "scheduler": spec.get("scheduler"),
        "upscale_by": spec.get("upscale_by"),
        "hires_denoise": spec.get("hires_denoise"),
        "region_strength": spec.get("region_strength"),
    }


def spec_from_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """从 API 图反推一份 DecisionSpec（资产列表用；不完整但够复现）。"""
    spec: dict[str, Any] = {}
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if cls in ("CheckpointLoaderSimple", "DiffusersLoader"):
            spec["model"] = {
                "loader": cls,
                "model_path": inputs.get("ckpt_name") or inputs.get("model_path") or "",
            }
        elif cls == "EmptyLatentImage":
            spec["width"] = inputs.get("width")
            spec["height"] = inputs.get("height")
        elif cls == "LatentUpscaleBy":
            spec["upscale_by"] = inputs.get("scale_by")
        elif cls == "ConditioningSetArea":
            spec["region_strength"] = inputs.get("strength")
        elif cls == "KSampler":
            for key, src in (
                ("steps", "steps"),
                ("cfg", "cfg"),
                ("sampler", "sampler_name"),
                ("scheduler", "scheduler"),
                ("seed", "seed"),
            ):
                if key not in spec and inputs.get(src) is not None:
                    spec[key] = inputs.get(src)
    return spec


def _positive_prompt(graph: dict[str, Any]) -> str:
    """从图里捞一句正向提示词（资产记录用；取第一个 CLIPTextEncode）。"""
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode":
            text = (node.get("inputs") or {}).get("text")
            if isinstance(text, str) and text:
                return text[:2000]
    return ""


# ---------------------------------------------------------------- B1 环境探查

def _capabilities(models: dict[str, list[str]], packs: list[str]) -> dict[str, list[str]]:
    """能做 / 缺什么（只讲事实，决策规则在 AGENT_SYSTEM 里）。"""
    can: list[str] = []
    gaps: list[str] = []
    bbox = models.get("ultralytics_bbox") or []

    if models.get("checkpoints") or models.get("diffusers"):
        can.append("出图：文生图 / hires 两段高清 / hires_regions 左右分栏区域采样")
    else:
        gaps.append("没有底模模型，出不了图")

    if models.get("ipadapter") and models.get("clip_vision"):
        can.append("IP-Adapter 锁脸（PLUS FACE 预设）：单角色跨镜头保持同一张脸")
    else:
        gaps.append("缺 IP-Adapter 权重或 CLIP Vision 编码器，角色锁脸不可用")

    if any(p.startswith("ComfyUI-Impact-Pack") for p in packs):
        can.append("Impact Pack：FaceDetailer 修脸/修手、YOLO 检测出 mask")
    else:
        gaps.append("没装 Impact Pack，修脸 / 检测 / 区域 mask 节点都不可用")

    if bbox:
        can.append("检测模型：" + "、".join(bbox))
    else:
        gaps.append("没有任何检测模型，修脸/修手也用不了")

    if not has_person_model(bbox):
        gaps.append("没有人物检测模型（现有人物框不出来），做不出「按人分块」的动态 mask")

    if not models.get("loras"):
        gaps.append("没有 LoRA")
    if not models.get("controlnet"):
        gaps.append("没有 ControlNet（姿势/深度控制不可用）")
    if not models.get("upscale_models"):
        gaps.append("没有放大模型（只能靠潜空间放大）")

    return {"can_do": can, "gaps": gaps}


async def _character_refs(db: AsyncSession, project: Project) -> list[dict[str, Any]]:
    """角色的参考图（IP-Adapter 用）：资产 id + 出图链路里的 ComfyUI input 文件名。

    文件名是确定式的 char_{角色id}_{资产id}.png —— 出图链路按这个名上传，
    submit_workflow 也会按同样的名自动补传，所以这里报给助手的名可以直接写进 LoadImage。
    """
    from sqlalchemy import select

    from app.models.tables import Character

    rows = list(
        (
            await db.execute(
                select(Character).where(Character.project_id == project.id).order_by(Character.id)
            )
        ).scalars().all()
    )
    out: list[dict[str, Any]] = []
    for c in rows:
        asset_id = c.portrait_asset_id or c.ref_asset_id
        if not asset_id:
            out.append(
                {"character_id": c.id, "name": c.name, "has_ref": False,
                 "note": "没有参考图：先用 generate_character_image 出 portrait=true 的单人正面像"}
            )
            continue
        out.append(
            {
                "character_id": c.id,
                "name": c.name,
                "has_ref": True,
                "asset_id": asset_id,
                "is_portrait": c.portrait_asset_id is not None,
                "comfy_input_name": f"char_{c.id}_{asset_id}.png",
            }
        )
    return out


async def inspect_environment(db: AsyncSession, project: Project, comfy) -> dict[str, Any]:
    """B1：把「这台机器现在能做什么、缺什么」一次性查清楚（只读）。"""
    from app.forge.catalog import TIER_LABELS, hardware_tier
    from app.services import workflow_assets as assets

    stats = await comfy.system_stats()
    device = (stats.get("devices") or [{}])[0]
    system = stats.get("system") or {}
    object_info = await comfy.object_info()
    models = model_inventory(object_info)

    vram_total = int(device.get("vram_total") or 0)
    vram_free = int(device.get("vram_free") or 0)
    tier = hardware_tier(vram_total)

    rows = await assets.list_workflows(db, project.id)
    active = [assets.summarize(w) for w in rows if w.status == "active"]
    others = [assets.summarize(w) for w in rows if w.status != "active"]

    return {
        "gpu": {
            "name": device.get("name"),
            "vram_total_gb": round(vram_total / 1024**3, 2),
            "vram_free_gb": round(vram_free / 1024**3, 2),
            "comfyui_version": system.get("comfyui_version"),
            "ram_total_gb": round(int(system.get("ram_total") or 0) / 1024**3, 1),
        },
        "tier": tier,
        "tier_label": TIER_LABELS.get(tier, tier),
        "models": models,
        "node_packs": _node_packs(),
        "node_count": len(object_info),
        "project": {
            "file_templates": [t["name"] for t in list_templates()],
            "active_workflows": active,
            "other_workflows": others[:8],
            "character_refs": await _character_refs(db, project),
        },
        **_capabilities(models, _node_packs()),
    }


# ---------------------------------------------------------------- B3 读工作流

async def _resolve_asset(db: AsyncSession, project: Project, args: dict) -> Any:
    """按 id / 名字找工作流资产（项目私有 + 全局）。找不到返回 None。"""
    from app.services import workflow_assets as assets

    wid = args.get("workflow_id")
    if wid is not None:
        wf = await assets.get_workflow(db, int(wid))
        if wf is None:
            return {"error": f"工作流资产 {wid} 不存在"}
        if wf.project_id not in (None, project.id):
            return {"error": f"工作流资产 {wid} 不属于本项目"}
        return wf

    name = str(args.get("name") or "").strip()
    if not name:
        return None
    rows = await assets.list_workflows(db, project.id)
    exact = [w for w in rows if w.name == name]
    if exact:
        return exact[0]
    partial = [w for w in rows if name in w.name]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        return {
            "error": f"有 {len(partial)} 份工作流匹配 {name!r}",
            "candidates": [{"id": w.id, "name": w.name, "kind": w.kind, "mode": w.mode} for w in partial],
        }
    return None


async def read_workflow(db: AsyncSession, project: Project, args: dict) -> dict[str, Any]:
    """B3：读一份工作流的结构摘要（不是全量 JSON）。

    来源三选一：workflow_id / name（资产库）、template（磁盘模板文件）。
    要看某个节点的具体参数，传 node_id。
    """
    node_id = args.get("node_id")
    template_name = str(args.get("template") or "").strip()

    if template_name:
        try:
            tpl = load_template(template_name)
        except FileNotFoundError as exc:
            return {"error": str(exc)}
        return {
            "source": "file_template",
            "name": tpl.name,
            "kind": tpl.kind,
            "spec": _spec_fields(tpl.decision),
            **graph_summary(tpl.workflow, node_id),
        }

    wf = await _resolve_asset(db, project, args)
    if isinstance(wf, dict):
        return wf
    if wf is None:
        return {
            "error": "需要 workflow_id / name / template 之一",
            "hint": "先用 list_workflows 看有哪些工作流资产",
        }
    return {
        "source": "workflow_asset",
        "id": wf.id,
        "name": wf.name,
        "kind": wf.kind,
        "mode": wf.mode,
        "status": wf.status,
        "version": wf.version,
        "spec": _spec_fields(wf.spec),
        **graph_summary(wf.graph or {}, node_id),
    }


# ---------------------------------------------------------------- B4 节点目录

async def list_nodes(comfy, args: dict) -> dict[str, Any]:
    """B4：从实机 /object_info 里找可编排的节点（不传关键词只给分类统计）。"""
    object_info = await comfy.object_info()
    keyword = str(args.get("keyword") or "").strip() or None
    limit = int(args.get("limit") or 25)
    return node_catalog(object_info, keyword, limit)


# ---------------------------------------------------------------- B5 提交自构图

async def _resolve_base(db: AsyncSession, project: Project, args: dict) -> dict[str, Any]:
    """submit_workflow 的 base：拿一份现成工作流的图当底稿（复制，不是改它）。"""
    from app.services import workflow_assets as assets

    base_id = args.get("base_workflow_id")
    if base_id is None:
        name = str(args.get("base_name") or "").strip()
        if not name:
            return {"error": "base_workflow_id / base_name 与 graph 至少给一个"}
        rows = await assets.list_workflows(db, project.id)
        hits = [w for w in rows if w.name == name] or [w for w in rows if name in w.name]
        if not hits:
            return {"error": f"找不到底稿工作流 {name!r}"}
        if len(hits) > 1:
            return {
                "error": f"有 {len(hits)} 份工作流匹配 {name!r}",
                "candidates": [{"id": w.id, "name": w.name} for w in hits],
            }
        wf = hits[0]
    else:
        wf = await assets.get_workflow(db, int(base_id))
        if wf is None:
            return {"error": f"工作流资产 {base_id} 不存在"}
        if wf.project_id not in (None, project.id):
            return {"error": f"工作流资产 {base_id} 不属于本项目"}
    return {"graph": copy.deepcopy(wf.graph or {}), "id": wf.id, "name": wf.name, "kind": wf.kind}


async def _ensure_ref_images(db: AsyncSession, project: Project, graph: dict[str, Any], comfy) -> None:
    """图里引用了角色参考图但 ComfyUI 那边还没这个文件 → 先补传。

    文件名是确定式的 char_{角色id}_{资产id}.png，出图链路与本工具用同一个名字。
    """
    for node in graph.values():
        if not isinstance(node, dict) or node.get("class_type") != "LoadImage":
            continue
        inputs = node.get("inputs") or {}
        name = inputs.get("image")
        if not isinstance(name, str):
            continue
        match = _CHAR_REF_RE.match(name)
        if not match:
            continue
        char_id, asset_id = int(match.group(1)), int(match.group(2))
        asset = await db.get(Asset, asset_id)
        if asset is None or asset.project_id != project.id:
            raise ValueError(
                f"参考图 {name!r} 对应的资产 {asset_id} 不存在（角色 {char_id}）——"
                "先用 generate_character_image 出 portrait 参考图"
            )
        from app.services.image_service import assets_root

        path = assets_root() / asset.file_path
        if not path.is_file():
            raise ValueError(f"参考图文件不存在：{path}")
        inputs["image"] = await comfy.upload_image(name, path.read_bytes())


async def submit_workflow(
    db: AsyncSession, project: Project, args: dict, comfy
) -> dict[str, Any]:
    """B5：提交一份自构的 API 图跑一次（护栏见模块头）。

    graph 可以是完整图；给了 base_workflow_id/base_name 时，graph 视为**叠加层**：
    同 id 节点覆盖底稿，新增节点追加，`_drop: ["30","31"]` 可删掉底稿节点。
    """
    from app.services import workflow_assets as assets

    started = time.monotonic()
    graph_input = args.get("graph")
    if graph_input is None:
        graph_input = {}
    if not isinstance(graph_input, dict):
        return {"error": "graph 必须是一个对象（API 格式节点字典）"}

    graph: dict[str, Any] = {}
    base_info: dict[str, Any] = {}
    if args.get("base_workflow_id") is not None or args.get("base_name"):
        base = await _resolve_base(db, project, args)
        if "error" in base:
            return base
        graph = base["graph"]
        base_info = {"base_workflow_id": base["id"], "base_name": base["name"]}

    for nid in graph_input.get("_drop") or []:
        graph.pop(str(nid), None)
    for nid, node in graph_input.items():
        if nid == "_drop":
            continue
        graph[str(nid)] = node

    if not graph:
        return {"error": "工作流为空：给 graph，或给 base_workflow_id 复制一份再改"}

    # 资产里的图带 {{prompt}}/{{seed}}/{{width}}/{{height}} 占位符（出图时由渲染层替换），
    # 直接提交给 ComfyUI 会被校验拒（seed 要 INT、尺寸要 INT），这里提前拦并说清要填什么。
    leftovers: set[str] = set()
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, str) and "{{" in value:
                leftovers.add(value)
    if leftovers:
        return {
            "error": "图里还有没填的占位符，不能直接提交",
            "placeholders": sorted(leftovers)[:10],
            "hint": "把 {{prompt}} 换成实际提示词、{{seed}} 换成整数、{{width}}/{{height}} 换成整数尺寸；"
            "提示词从 inspect_image / get_storyboard 拿，尺寸从工作流 spec 拿",
        }

    name = str(args.get("name") or "").strip()
    if not name:
        return {"error": "必须给 name（新建的工作流资产名）"}

    # —— 护栏 3：节点白名单（class_type 必须在实机 /object_info 里）——
    object_info = await comfy.object_info()
    classes = {
        str(n.get("class_type")) for n in graph.values() if isinstance(n, dict)
    }
    unknown = sorted(c for c in classes if c not in object_info)
    if unknown:
        return {
            "error": "有节点没装/没加载，未提交",
            "unknown_nodes": unknown,
            "hint": "用 list_nodes 查实机有哪些节点；装新节点包要重启 ComfyUI",
        }
    if len(graph) > MAX_GRAPH_NODES:
        return {"error": f"节点数 {len(graph)} 超过上限 {MAX_GRAPH_NODES}"}

    # —— 护栏 2：对照实机 /object_info 校验（必填项 / 连线 / 枚举）——
    errors = validate_workflow(graph, object_info)
    if errors:
        return {
            "error": "工作流不合法，未提交",
            "validation_errors": errors[:20],
            "hint": "按 validation_errors 改图；连线的 [源节点id, 槽位] 槽位要对应源节点输出顺序",
        }
    if not any(
        (object_info.get(c) or {}).get("output_node") for c in classes
    ):
        return {
            "error": "图里没有输出节点（PreviewImage / SaveImage），ComfyUI 不会产出图片",
        }

    try:
        await _ensure_ref_images(db, project, graph, comfy)
    except (ValueError, OSError, ComfyError) as exc:
        return {"error": f"参考图处理失败，未提交：{exc}"}

    # —— 护栏 1：只新建资产，绝不改已有（同名会被拒绝）——
    spec = spec_from_graph(graph)
    kind = str(args.get("kind") or "shot")
    if kind not in ("shot", "character"):
        kind = "shot"
    try:
        wf = await assets.create_workflow(
            db, project_id=project.id, name=name, kind=kind,
            spec=spec, graph=graph, default_negative="", source="agent",
        )
    except ValueError as exc:
        return {"error": str(exc)}

    # —— 护栏 4：失败把 node_errors 原样带回去 ——
    try:
        prompt_id = await comfy.queue_prompt(graph)
        images = await comfy.wait(prompt_id)
        data = await comfy.view(images[0])
    except ComfyError as exc:
        details = exc.details or {}
        return {
            "error": str(exc),
            # 400 校验错误：details 里是 node_errors；执行期错误：details 是 {node_id, node_type, message}
            "node_errors": details.get("node_errors") or details or None,
            "workflow_id": wf.id,
            "workflow_name": name,
            "note": "这份资产已建成 draft（未启用），可以 read_workflow 看结构后改图，换个 name 再提交",
        }

    from app.services.image_service import assets_root

    root = assets_root()
    rel_dir = Path("data") / "assets" / str(project.id)
    (root / rel_dir).mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:48]
    rel_path = rel_dir / f"workflow_{safe}_{prompt_id[:8]}.png"
    (root / rel_path).write_bytes(data)

    asset = Asset(
        project_id=project.id,
        kind="workflow",
        ref_id=args.get("shot_id"),
        file_path=rel_path.as_posix(),
        prompt=_positive_prompt(graph),
        seed=spec.get("seed"),
        template_name=name,
        meta={
            "width": spec.get("width"), "height": spec.get("height"),
            "steps": spec.get("steps"), "cfg": spec.get("cfg"),
            "sampler": spec.get("sampler"), "scheduler": spec.get("scheduler"),
            "model": (spec.get("model") or {}).get("model_path"),
            "prompt_id": prompt_id, "workflow_id": wf.id,
        },
    )
    db.add(asset)
    await db.flush()
    await db.refresh(asset)
    await db.commit()

    return {
        "ok": True,
        "workflow_id": wf.id,
        "workflow_name": name,
        "workflow_mode": wf.mode,
        "workflow_status": wf.status,
        **base_info,
        "prompt_id": prompt_id,
        "asset": {"id": asset.id, "kind": "workflow"},
        "url": f"/api/assets/{asset.id}/file",
        "elapsed_sec": round(time.monotonic() - started, 1),
        "note": "已固化成工作流资产（draft，未启用）。要用它出正式镜头图，先 activate_workflow 启用它",
    }


__all__ = [
    "inspect_environment",
    "list_nodes",
    "read_workflow",
    "spec_from_graph",
    "submit_workflow",
]
