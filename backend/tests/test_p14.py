"""P14 割视频收口：视频平台素材包导出 + IP-Adapter 锁脸默认参数。

本地视频（动态漫画成片 + Wan 单镜）整体撤出产品，只留素材包导出（喂即梦/可灵）。
"""
import json
from types import SimpleNamespace as NS

import pytest

from app.forge.builder import build_dynamic_mask
from app.services import workflow_assets as assets
from app.services.exporter import _motion_prompt, _timeline, video_prompts_json


# ---- 运镜映射：中文分镜术语 → 平台英文短句 ----


def test_motion_prompt_maps_common_moves():
    assert _motion_prompt("固定") == "static camera"
    assert _motion_prompt("推") == "slow push in"
    assert _motion_prompt("拉") == "slow pull back"
    assert _motion_prompt("摇") == "pan"
    assert _motion_prompt("移") == "tracking shot"
    assert _motion_prompt("跟") == "follow shot"
    assert _motion_prompt("环") == "orbiting move"


def test_motion_prompt_falls_back_to_static():
    assert _motion_prompt("") == "static camera"
    assert _motion_prompt(None) == "static camera"
    assert _motion_prompt("看不懂的运镜") == "static camera"


# ---- 素材包：timeline 补字段 + video_prompts.json 只列有图镜 ----


def _shot(shot_id, seq, camera_move="固定", prompt="1girl, corridor"):
    return NS(
        id=shot_id, seq=seq, duration_sec=4, dialogue="",
        shot_size="中景", camera_move=camera_move,
        image_prompt_en=prompt, transition="", sfx="", emotion="",
    )


def _data():
    s1 = _shot(1, 1, camera_move="推")  # 已出图
    s2 = _shot(2, 2, camera_move="移")  # 缺图（占位）
    sc = NS(seq=1, title="t", summary="", visual_prompt="", shots=[s1, s2])
    return {
        "scenes": [sc],
        "latest_shot_asset": {1: NS(file_path="x.png")},  # 只有 s1 有图
        "script": NS(version=1),
    }


def test_timeline_rows_carry_prompt_and_motion():
    rows = _timeline(_data())
    by_label = {r["label"]: r for r in rows}
    assert by_label["S01_01"]["image_prompt_en"] == "1girl, corridor"
    assert by_label["S01_01"]["motion_prompt"] == "slow push in"
    assert by_label["S01_02"]["motion_prompt"] == "tracking shot"


def test_video_prompts_skip_placeholder_shots():
    project = NS(id=1, name="测试")
    vp = json.loads(video_prompts_json(_data(), project))
    assert vp["shot_count"] == 1
    assert [s["label"] for s in vp["shots"]] == ["S01_01"]
    assert vp["shots"][0]["first_frame"] == "shots/S01_01.png"
    # prompt = 画面 + 运镜；负面词非空
    assert vp["shots"][0]["prompt"] == "1girl, corridor, slow push in"
    assert vp["shots"][0]["negative"]
    assert vp["skipped_placeholders"] == ["S01_02"]


# ---- IP-Adapter 锁脸默认参数 ----


def _spec(**over):
    spec = {
        "model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
        "width": 896, "height": 1344, "steps": 32, "cfg": 5.5,
        "sampler": "dpmpp_2m", "scheduler": "karras",
        "upscale_by": 1.3, "hires_steps": 10, "hires_denoise": 0.45,
        "region_strength": 0.8,
        "char_refs": ["char_3_11.png", "char_4_12.png"],
        "detector": "bbox/yolov8n.pt",
    }
    spec.update(over)
    return spec


def test_dynamic_mask_lock_defaults():
    """P14：锁脸默认 0.65 + style transfer（旧 0.85+linear 会把参考图画风推进镜头）。"""
    graph = build_dynamic_mask(_spec())
    ipa = [n for n in graph.values() if n["class_type"] == "IPAdapterRegionalConditioning"]
    assert len(ipa) == 2
    for n in ipa:
        assert n["inputs"]["image_weight"] == 0.65
        assert n["inputs"]["weight_type"] == "style transfer"


def test_dynamic_mask_lock_overridable():
    """显式传 lock_* 时按传入值（不覆盖用户自定义）。"""
    graph = build_dynamic_mask(_spec(lock_image_weight=0.5, lock_weight_type="linear"))
    n = next(n for n in graph.values() if n["class_type"] == "IPAdapterRegionalConditioning")
    assert n["inputs"]["image_weight"] == 0.5
    assert n["inputs"]["weight_type"] == "linear"


@pytest.mark.asyncio
async def test_refresh_lock_defaults_rebuilds_stale_only(db_session_factory):
    """只重渲还烘着旧默认 linear 的图；重渲后幂等（再跑不再命中）。"""
    from app.models.tables import Project

    async with db_session_factory() as db:
        project = Project(name="P14", idea="x", status="draft")
        db.add(project)
        await db.flush()
        await db.refresh(project)

        stale = await assets.create_workflow(
            db, project_id=project.id, name="旧默认", kind="shot", mode="dynamic_mask",
            spec=_spec(),
            graph={"51": {"class_type": "IPAdapterRegionalConditioning",
                          "inputs": {"weight_type": "linear", "image_weight": 0.85}}},
        )
        await assets.set_active(db, stale, True)
        await db.commit()

        changed = await assets.refresh_lock_defaults(db)
        await db.commit()
        assert changed == 1
        rebuilt = next(
            n for n in (stale.graph or {}).values()
            if n.get("class_type") == "IPAdapterRegionalConditioning"
        )
        assert rebuilt["inputs"]["weight_type"] == "style transfer"

        # 幂等：graph 已是新默认 → 再跑不再命中
        assert await assets.refresh_lock_defaults(db) == 0
