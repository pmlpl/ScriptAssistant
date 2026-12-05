"""P5.1 工作流资产：(project_id, kind, mode) 维度的工作流库。

- 全局资产：project_id=None；项目私有：project_id=项目 id（同 kind+mode 覆盖全局）。
- 结构由 `forge/builder.py` 确定性渲染，本模块只管存取/启用/解析，不手搓节点。
- 同一 (project_id, kind, mode) 只允许一份 active；出图时按 need_mode 解析。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.comfy.templates import WorkflowTemplate, workflows_dir
from app.forge.builder import BUILDERS
from app.models.tables import Workflow

MODES = tuple(BUILDERS)  # txt2img / hires / hires_regions


def infer_mode(graph: dict[str, Any] | None) -> str:
    """从节点图推断模式：动态人物 mask → hires_regions → hires → txt2img。"""
    nodes = graph or {}
    classes = {str(n.get("class_type")) for n in nodes.values() if isinstance(n, dict)}
    if "UltralyticsDetectorProvider" in classes and "IPAdapterRegionalConditioning" in classes:
        return "dynamic_mask"
    if "ConditioningCombine" in classes and "ConditioningSetArea" in classes:
        return "hires_regions"
    if "LatentUpscaleBy" in classes or "ImageUpscaleWithModel" in classes:
        return "hires"
    return "txt2img"


def build_graph(spec: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode not in BUILDERS:
        raise ValueError(f"未知工作流模式 {mode!r}（可选：{list(BUILDERS)}）")
    return BUILDERS[mode](spec)


def to_template(wf: Workflow) -> WorkflowTemplate:
    """资产 → 模板对象（image_service 渲染用，字段与文件模板同构）。"""
    return WorkflowTemplate(
        name=wf.name,
        kind=wf.kind,  # type: ignore[arg-type]
        hardware_tier=str((wf.spec or {}).get("tier", "lite")),
        created_at=wf.created_at.isoformat() if wf.created_at else "",
        decision=dict(wf.spec or {}),
        default_negative=wf.default_negative or "",
        workflow=dict(wf.graph or {}),
    )


async def _name_taken(
    db: AsyncSession, project_id: int | None, name: str, exclude_id: int | None = None
) -> bool:
    q = select(Workflow.id).where(Workflow.name == name)
    q = q.where(Workflow.project_id.is_(None)) if project_id is None else q.where(
        Workflow.project_id == project_id
    )
    if exclude_id:
        q = q.where(Workflow.id != exclude_id)
    return (await db.scalar(q.limit(1))) is not None


async def list_workflows(
    db: AsyncSession, project_id: int | None = None, kind: str | None = None
) -> list[Workflow]:
    """全局 + 指定项目的工作流（项目条目排前面，同 mode 时项目覆盖全局）。"""
    q = select(Workflow)
    if project_id is None:
        q = q.where(Workflow.project_id.is_(None))
    else:
        q = q.where((Workflow.project_id.is_(None)) | (Workflow.project_id == project_id))
    if kind:
        q = q.where(Workflow.kind == kind)
    rows = list((await db.execute(q)).scalars().all())
    rows.sort(key=lambda w: (w.project_id is None, w.kind, w.mode, -w.id))
    return rows


async def get_workflow(db: AsyncSession, workflow_id: int) -> Workflow | None:
    return await db.get(Workflow, workflow_id)


async def create_workflow(
    db: AsyncSession,
    *,
    project_id: int | None,
    name: str,
    kind: str,
    spec: dict[str, Any],
    mode: str | None = None,
    graph: dict[str, Any] | None = None,
    default_negative: str = "",
    source: str = "manual",
    sample_file: str = "",
) -> Workflow:
    name = name.strip()
    if not name:
        raise ValueError("工作流名不能为空")
    mode = mode or infer_mode(graph) or "txt2img"
    if await _name_taken(db, project_id, name):
        raise ValueError(f"同范围内已存在同名工作流 {name!r}")
    graph = graph or build_graph(spec, mode)
    wf = Workflow(
        project_id=project_id,
        name=name,
        kind=kind,
        mode=mode,
        spec=spec,
        graph=graph,
        default_negative=default_negative or str(spec.get("negative", "")),
        status="draft",
        source=source,
        sample_file=sample_file,
    )
    db.add(wf)
    await db.flush()
    await db.refresh(wf)
    return wf


async def update_workflow(
    db: AsyncSession,
    wf: Workflow,
    *,
    name: str | None = None,
    spec: dict[str, Any] | None = None,
    mode: str | None = None,
) -> Workflow:
    if name is not None and name.strip() and name.strip() != wf.name:
        if await _name_taken(db, wf.project_id, name.strip(), exclude_id=wf.id):
            raise ValueError(f"同范围内已存在同名工作流 {name.strip()!r}")
        wf.name = name.strip()
    if mode is not None and mode != wf.mode:
        if mode not in MODES:
            raise ValueError(f"未知工作流模式 {mode!r}")
        wf.mode = mode
    if spec is not None:
        wf.spec = spec
        wf.default_negative = str(spec.get("negative", wf.default_negative or ""))
        wf.graph = build_graph(spec, wf.mode)
        wf.version = int(wf.version or 1) + 1
    await db.flush()
    await db.refresh(wf)
    return wf


async def refresh_lock_defaults(db: AsyncSession) -> int:
    """P14：把已启用 dynamic_mask 资产里烘死的旧锁脸参数按新默认重渲一遍。

    builder.py 改 image_weight/weight_type 默认值只影响新建/重建；已 active 的资产
    存的是成品 graph（graph 列），得重建才生效。幂等：只重渲 weight_type 仍是旧默认
    "linear" 的图，重渲后变 "composition"，下次启动不再命中、不重复写、不 bump version。
    """
    rows = list(
        (
            await db.execute(
                select(Workflow).where(
                    Workflow.mode == "dynamic_mask", Workflow.status == "active"
                )
            )
        ).scalars().all()
    )
    changed = 0
    for wf in rows:
        stale = any(
            isinstance(n, dict)
            and n.get("class_type") == "IPAdapterRegionalConditioning"
            and (n.get("inputs") or {}).get("weight_type") == "linear"
            for n in (wf.graph or {}).values()
        )
        if not stale:
            continue
        wf.graph = build_graph(dict(wf.spec or {}), wf.mode)
        changed += 1
    if changed:
        await db.flush()
    return changed


async def set_active(db: AsyncSession, wf: Workflow, active: bool = True) -> Workflow:
    """启用/停用：同 (scope, kind, mode) 互斥，先停兄弟再启用本份。"""
    scope = wf.project_id
    q = select(Workflow).where(Workflow.kind == wf.kind, Workflow.mode == wf.mode)
    q = q.where(Workflow.project_id.is_(None)) if scope is None else q.where(
        Workflow.project_id == scope
    )
    for sibling in (await db.execute(q)).scalars().all():
        if active and sibling.id == wf.id:
            sibling.status = "active"
        elif active:
            sibling.status = "draft"
    if not active:
        wf.status = "draft"
    await db.flush()
    await db.refresh(wf)
    return wf


async def duplicate_workflow(
    db: AsyncSession, wf: Workflow, *, target_project_id: int | None = None, name: str | None = None
) -> Workflow:
    base = name or f"{wf.name}-副本"
    candidate, i = base, 1
    while await _name_taken(db, target_project_id, candidate):
        i += 1
        candidate = f"{base}{i}"
    copy = Workflow(
        project_id=target_project_id,
        name=candidate,
        kind=wf.kind,
        mode=wf.mode,
        spec=json.loads(json.dumps(wf.spec or {})),
        graph=json.loads(json.dumps(wf.graph or {})),
        default_negative=wf.default_negative,
        status="draft",
        source=wf.source,
        sample_file="",
    )
    db.add(copy)
    await db.flush()
    await db.refresh(copy)
    return copy


async def delete_workflow(db: AsyncSession, wf: Workflow) -> None:
    await db.delete(wf)
    await db.flush()


async def _dynamic_refs_exist(db: AsyncSession, project_id: int, wf: Workflow) -> bool:
    """dynamic_mask 资产能不能用：它把两张角色参考图**烘进图里**了。

    角色还没出 portrait 时，图里的 char_{角色id}_{资产id}.png 不存在 → 提交必然失败。
    这种资产直接跳过（退到 hires_regions），不要让整个镜头出不了图。
    """
    from app.models.tables import Asset

    refs = [str(r) for r in ((wf.spec or {}).get("char_refs") or []) if r]
    if not refs:
        return False
    for ref in refs:
        name = Path(ref).stem  # char_42_129
        parts = name.split("_")
        if len(parts) != 3 or parts[0] != "char":
            return False
        asset = await db.get(Asset, int(parts[2]))
        if asset is None or asset.project_id != project_id:
            return False
    return True


async def resolve_for_generation(
    db: AsyncSession, project_id: int, kind: str, people: int = 0,
    wide_shot: bool = False,
) -> Workflow | None:
    """出图解析：项目 active 优先于全局；按人数选模式，再退到任意 active。

    双人镜（people>=2）优先 dynamic_mask（它就是 hires_regions 的升级版：多了按人分块的
    IP-Adapter 区域条件），没有才退 hires_regions；dynamic_mask 的参考图不存在时跳过它。

    P13.6：双人远景/全景不走区域模板（纵深场景被左右对半切裁掉人物），wide_shot=True 时
    把区域模式从候选里去掉，直接选单段 hires。
    """
    if people >= 2:
        # 默认顺序：wide shot 优先单段 hires（区域模板会把纵深场景裁到边框）
        if wide_shot:
            want_modes = ["hires", "dynamic_mask", "hires_regions"]
        else:
            want_modes = ["dynamic_mask", "hires_regions", "hires"]
    else:
        want_modes = ["hires"]
    want_modes += ["txt2img"]

    # P13.6：wide shot 优先保证「单段 hires 跨 scope 兜底」，所以按 mode 优先遍历；
    # 非 wide shot 仍保持项目级优先（同 scope 内按 mode 优先级）。
    scopes = [project_id, None]
    if wide_shot:
        order = [(scope, mode) for mode in want_modes for scope in scopes]
    else:
        order = [(scope, mode) for scope in scopes for mode in want_modes]

    for scope, mode in order:
        q = (
            select(Workflow)
            .where(
                Workflow.kind == kind,
                Workflow.mode == mode,
                Workflow.status == "active",
            )
            .order_by(Workflow.id.desc())
            .limit(1)
        )
        q = q.where(Workflow.project_id.is_(None)) if scope is None else q.where(
            Workflow.project_id == scope
        )
        row = await db.scalar(q)
        if row is None:
            continue
        if row.mode == "dynamic_mask" and not await _dynamic_refs_exist(
            db, project_id, row
        ):
            continue  # 参考图还没出（角色没 portrait）→ 跳过这份资产
        return row
    return None


async def seed_from_files(db: AsyncSession) -> int:
    """把 backend/workflows/*.json 幂等导入为全局资产（首发迁移用）。

    已存在同名全局资产则跳过；未指定 active，由用户在界面启用。
    """
    if not workflows_dir().exists():
        return 0
    existing = {
        w.name
        for w in (
            await db.execute(select(Workflow).where(Workflow.project_id.is_(None)))
        ).scalars().all()
    }
    created = 0
    for p in sorted(workflows_dir().glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        name = str(data.get("name") or p.stem)
        if name in existing:
            continue
        graph = data.get("workflow") or {}
        decision = data.get("decision") or {}
        mode = infer_mode(graph)
        db.add(
            Workflow(
                project_id=None,
                name=name,
                kind=str(data.get("kind") or "shot"),
                mode=mode,
                spec=decision,
                graph=graph,
                default_negative=str(data.get("default_negative") or ""),
                status="draft",
                source=str(decision.get("source") or "rule"),
            )
        )
        existing.add(name)
        created += 1
    if created:
        await db.flush()
    return created


def summarize(wf: Workflow) -> dict[str, Any]:
    """列表项摘要（不返回整张节点图）。"""
    spec = wf.spec or {}
    return {
        "id": wf.id,
        "project_id": wf.project_id,
        "scope": "project" if wf.project_id is not None else "global",
        "name": wf.name,
        "kind": wf.kind,
        "mode": wf.mode,
        "status": wf.status,
        "source": wf.source,
        "version": wf.version,
        "model": (spec.get("model") or {}).get("model_path"),
        "width": spec.get("width"),
        "height": spec.get("height"),
        "steps": spec.get("steps"),
        "cfg": spec.get("cfg"),
        "upscale_by": spec.get("upscale_by"),
        "sample_file": wf.sample_file or None,
        "sample_url": f"/api/comfy/forge/samples/{wf.sample_file}" if wf.sample_file else None,
        "updated_at": wf.updated_at.isoformat() if wf.updated_at else None,
    }


__all__ = [
    "MODES",
    "build_graph",
    "create_workflow",
    "delete_workflow",
    "duplicate_workflow",
    "get_workflow",
    "infer_mode",
    "list_workflows",
    "resolve_for_generation",
    "refresh_lock_defaults",
    "seed_from_files",
    "set_active",
    "summarize",
    "to_template",
    "update_workflow",
]
