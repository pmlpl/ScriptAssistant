"""P3 出图编排（业务层）：提示词 → 模板渲染 → ComfyUI 提交/轮询/取图 → 落盘 → 写 assets。

harness 在这里把 ComfyUI 当工具用：模板来自工坊验收后的 workflows/*.json，
业务层只负责把 prompt_factory 的提示词填进去，不碰节点图。
全异步；ComfyClient 的异常原样向上抛，由路由层映射 503/502。
"""
from __future__ import annotations

import random
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.comfy.client import ComfyClient, ComfyError, ImageRef
from app.comfy.templates import load_template, render, used_placeholders
from app.config import BACKEND_DIR
from app.models.tables import Asset, Character, Project, Shot

ASSETS_DIR = BACKEND_DIR / "data" / "assets"


def assets_root() -> Path:
    """资产落盘根目录 = backend/。测试 monkeypatch BACKEND_DIR 到临时目录，避免污染真实 data/。"""
    return BACKEND_DIR


# 吃 MODEL 的节点：采样与细节修复都要接参考图，否则修脸段会用回无参考的模型
_MODEL_CONSUMERS = ("KSampler", "KSamplerAdvanced", "FaceDetailer")


def inject_character_ref(
    graph: dict,
    images: str | list[str],
    *,
    preset: str = "PLUS FACE (portraits)",
    weight: float | None = None,
) -> dict:
    """把角色参考图作为 IP-Adapter 条件注入已渲染的 API 图。

    参考图每个角色不同，不能写死在模板里，所以渲染后动态插节点：
    LoadImage → IPAdapterUnifiedLoader → IPAdapterAdvanced，串成一条 MODEL 链，
    再把所有吃 MODEL 的节点改接到链尾。多个角色就多串一组（双人镜头各锁一张脸）。
    """
    names = [images] if isinstance(images, str) else list(images)
    names = [n for n in names if n]
    if not names:
        return graph

    consumers = [
        nid
        for nid, node in graph.items()
        if node.get("class_type") in _MODEL_CONSUMERS
        and isinstance(node.get("inputs", {}).get("model"), list)
    ]
    if not consumers:
        return graph  # 图里没有采样节点（异常模板），原样返回，不影响出图

    # 单人 0.5 已验证；多人串联时单个权重压低，否则两张脸会互相盖过去
    each = float(weight) if weight is not None else (0.5 if len(names) == 1 else 0.55)
    model_ref = graph[consumers[0]]["inputs"]["model"]

    def take_id(start: int) -> str:
        i = start
        while str(i) in graph:
            i += 1
        return str(i)

    # 双人：按画面左右切两块矩形 mask，让两张参考各管半边，
    # 否则串在一条 MODEL 链上会互相污染（实测：男主修好了，女主发色被带跑）
    masks: list[str | None] = [None] * len(names)
    size = _latent_size(graph)
    if len(names) == 2 and size[0] > 0:
        width, height = size
        half = max(64, width // 2 // 8 * 8)
        zero_id = take_id(90)
        graph[zero_id] = {
            "class_type": "SolidMask",
            "inputs": {"value": 0.0, "width": width, "height": height},
        }
        left_id = take_id(91)
        graph[left_id] = {
            "class_type": "SolidMask",
            "inputs": {"value": 1.0, "width": half, "height": height},
        }
        right_id = take_id(92)
        graph[right_id] = {
            "class_type": "MaskComposite",
            "inputs": {
                "destination": [zero_id, 0],
                "source": [left_id, 0],
                "x": half,
                "y": 0,
                "operation": "add",
            },
        }
        masks = [left_id, right_id]

    for name, mask_id in zip(names, masks):
        img_id = take_id(90)
        graph[img_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        load_id = take_id(91)
        graph[load_id] = {
            "class_type": "IPAdapterUnifiedLoader",
            "inputs": {"model": model_ref, "preset": preset},
        }
        apply_inputs: dict = {
            "model": [load_id, 0],
            "ipadapter": [load_id, 1],
            "image": [img_id, 0],
            "weight": each,
            "weight_type": "linear",
            "combine_embeds": "concat",
            "start_at": 0.0,
            "end_at": 1.0,
            "embeds_scaling": "V only",
        }
        if mask_id is not None:
            apply_inputs["attn_mask"] = [mask_id, 0]
        apply_id = take_id(92)
        graph[apply_id] = {"class_type": "IPAdapterAdvanced", "inputs": apply_inputs}
        model_ref = [apply_id, 0]

    for nid in consumers:
        graph[nid]["inputs"]["model"] = model_ref
    return graph


def _latent_size(graph: dict) -> tuple[int, int]:
    """从空 latent 节点取画布尺寸，用来切区域 mask。取不到就返回 (0, 0)（退回无 mask）。"""
    for node in graph.values():
        if not str(node.get("class_type", "")).startswith("Empty"):
            continue
        inputs = node.get("inputs") or {}
        width, height = inputs.get("width"), inputs.get("height")
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            return width, height
    return (0, 0)


def render_workflow(tpl, prompts: dict, seed: int) -> dict:
    """填模板。区域条件模板（含 {{prompt2}}）走分角色填法，普通模板用整段 prompt。"""
    d = tpl.decision
    prefix = str(d.get("positive_prefix") or "")
    full_prompt = ", ".join(x for x in (prefix, prompts.get("prompt") or "") if x)
    full_negative = ", ".join(
        x for x in (tpl.default_negative, prompts.get("negative") or "") if x
    )
    params: dict = {
        "prompt": full_prompt,
        "negative": full_negative,
        "seed": seed,
        "width": int(d.get("width", 512)),
        "height": int(d.get("height", 768)),
    }
    if "prompt2" in used_placeholders(tpl.workflow):
        chars = prompts.get("characters") or []
        params["prompt"] = ", ".join(x for x in (prefix, prompts.get("head") or "") if x)
        params["prompt2"] = chars[0] if len(chars) > 0 else ""
        params["prompt3"] = chars[1] if len(chars) > 1 else ""
    workflow = render(tpl.workflow, **params)
    return {"workflow": workflow, "prompt": full_prompt, "negative": full_negative}


def new_seed() -> int:
    return random.randint(1, 2**31 - 1)


def resolve_template_name(kind: str, template_name: str | None = None, people: int = 0) -> str:
    """模板优选：显式指定 > 双人区域模板 `{kind}_hires2`（people≥2）> `{kind}_hires` > `{kind}`。"""
    if template_name:
        return template_name
    candidates = [f"{kind}_hires2"] if people >= 2 else []
    candidates.append(f"{kind}_hires")
    for name in candidates:
        try:
            load_template(name)
        except FileNotFoundError:
            continue
        return name
    return kind


async def resolve_template(
    db: AsyncSession, project: Project, kind: str, people: int = 0,
    template_name: str | None = None, workflow_id: int | None = None,
):
    """选工作流：显式资产 id → 显式文件名 → 资产库（项目 active > 全局 active，按人数选模式）→ 文件模板兜底。"""
    from app.services import workflow_assets as assets

    if workflow_id is not None:
        wf = await assets.get_workflow(db, workflow_id)
        if wf is not None and wf.kind == kind and wf.project_id in (None, project.id):
            return assets.to_template(wf), wf.name
    if template_name:
        return load_template(template_name), template_name
    wf = await assets.resolve_for_generation(db, project.id, kind, people)
    if wf is not None:
        return assets.to_template(wf), wf.name
    name = resolve_template_name(kind, None, people)
    return load_template(name), name


async def _save(
    db: AsyncSession,
    comfy: ComfyClient,
    project: Project,
    *,
    kind: str,
    ref_id: int,
    tpl,
    template_name: str,
    prompts: dict,
    seed: int | None,
    dry_run: bool,
    character_refs: list[Asset] | None = None,
) -> dict:
    seed = seed if seed is not None else new_seed()
    rendered = render_workflow(tpl, prompts, seed)
    if character_refs and not dry_run:
        # 参考图上传失败只降级成普通出图，不能让整张图失败
        try:
            names = []
            for ref in character_refs:
                ref_bytes = (assets_root() / ref.file_path).read_bytes()
                names.append(
                    await comfy.upload_image(f"char_{ref.ref_id}_{ref.id}.png", ref_bytes)
                )
            rendered["workflow"] = inject_character_ref(rendered["workflow"], names)
        except (OSError, ComfyError):
            pass
    if dry_run:
        # 离线兜底：把填好提示词的 API 格式工作流交给用户手动拖进 ComfyUI
        return {"dry_run": True, "template": template_name, "seed": seed, **rendered}

    prompt_id = await comfy.queue_prompt(rendered["workflow"])
    images: list[ImageRef] = await comfy.wait(prompt_id)
    data = await comfy.view(images[0])

    root = assets_root()
    rel_dir = Path("data") / "assets" / str(project.id)
    (root / rel_dir).mkdir(parents=True, exist_ok=True)
    rel_path = rel_dir / f"{kind}_{ref_id}_{seed}_{prompt_id[:8]}.png"
    (root / rel_path).write_bytes(data)

    d = tpl.decision
    asset = Asset(
        project_id=project.id,
        kind=kind,
        ref_id=ref_id,
        file_path=rel_path.as_posix(),
        prompt=rendered["prompt"],
        negative_prompt=rendered["negative"],
        seed=seed,
        template_name=template_name,
        meta={
            "width": d.get("width"), "height": d.get("height"), "steps": d.get("steps"),
            "cfg": d.get("cfg"), "sampler": d.get("sampler"), "scheduler": d.get("scheduler"),
            "model": d.get("model"), "prompt_id": prompt_id,
        },
    )
    db.add(asset)
    await db.flush()
    # created_at 是 server_default：MySQL/asyncmy 不会回填（SQLite 有 RETURNING 会回填，测试里看不出），
    # 不 refresh 就读会触发惰性刷新 → MissingGreenlet（docs/06 坑）
    await db.refresh(asset)
    return {
        "dry_run": False, "asset": asset, "template": template_name, "seed": seed,
        "prompt": rendered["prompt"], "negative": rendered["negative"],
    }


async def generate_character(
    db: AsyncSession, comfy: ComfyClient, character: Character, project: Project,
    *, seed: int | None = None, dry_run: bool = False, template_name: str | None = None,
    workflow_id: int | None = None, portrait: bool = False,
) -> dict:
    from app.services.prompt_factory import build_character_image_prompt

    if not character.appearance_prompt:
        raise LookupError("该角色还没有形象提示词：请先完成 clarify 并调用 /characters/{id}/prompt")
    prompts = build_character_image_prompt(character, project, portrait=portrait)
    tpl, name = await resolve_template(db, project, "character", 1, template_name, workflow_id)
    result = await _save(
        db, comfy, project, kind="character", ref_id=character.id,
        tpl=tpl, template_name=name, prompts=prompts, seed=seed, dry_run=dry_run,
    )
    if not dry_run:
        # 第一张图默认成为角色卡基准图；用户可用 /characters/{id}/ref 换
        if portrait:
            character.portrait_asset_id = result["asset"].id
        elif character.ref_asset_id is None:
            character.ref_asset_id = result["asset"].id
        await db.commit()
    return result


async def generate_shot(
    db: AsyncSession, comfy: ComfyClient, shot: Shot, project: Project,
    characters: list[Character], *, seed: int | None = None, dry_run: bool = False,
    template_name: str | None = None, workflow_id: int | None = None,
) -> dict:
    from app.services.prompt_factory import build_shot_image_prompt

    if not shot.image_prompt_en:
        raise LookupError("该镜头还没有英文出图 tag（image_prompt_en 为空）：请重跑一次 split")
    prompts = build_shot_image_prompt(shot, project, characters)
    people = len(prompts["characters"])
    tpl, name = await resolve_template(db, project, "shot", people, template_name, workflow_id)
    # P8：双人同图锁两张脸在当前区域采样模板上会互相干扰（实测见 P8 交付说明）：
    # 区域模板本身已按左右分区重绘，再叠 attn_mask/双 IPAdapter 会切碎人物。
    # 所以默认只锁第一个有参考图的角色（稳定优先）；要试双参考把 [:1] 改成 [:2]。
    ref_ids = [
        c.portrait_asset_id or c.ref_asset_id
        for c in characters
        if c.portrait_asset_id or c.ref_asset_id
    ][:1]
    ref_assets = [a for a in [await db.get(Asset, i) for i in ref_ids] if a is not None]
    result = await _save(
        db, comfy, project, kind="shot", ref_id=shot.id,
        tpl=tpl, template_name=name, prompts=prompts, seed=seed, dry_run=dry_run,
        character_refs=ref_assets,
    )
    shot.prompt = result["prompt"]  # 最终英文提示词落库，便于复现/对照
    if not dry_run:
        shot.status = "generated"
        await db.commit()
    return result
