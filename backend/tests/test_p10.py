"""P10 dynamic_mask：按人分块的动态 mask + 区域 IP-Adapter 条件（双人锁脸）。"""
import pytest

from app.comfy.validator import validate_workflow
from app.forge.builder import build_dynamic_mask
from app.services import workflow_assets as assets
from tests import fakes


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


def _graph(**over):
    return build_dynamic_mask(_spec(**over))


@pytest.mark.asyncio
async def test_dynamic_mask_graph_passes_real_object_info_validation():
    """整张图必须能过实机节点规格校验（渲染后）——不合法就不该提交。"""
    from app.comfy import templates as T

    rendered = T.render(
        _graph(),
        prompt="2people, corridor, warm light", prompt2="1girl, long black hair",
        prompt3="1boy, short black hair", negative="lowres, watermark",
        seed=12345, width=896, height=1344,
    )
    object_info = await fakes.FakeComfy().object_info()
    errors = validate_workflow(rendered, object_info)
    assert errors == []


def test_dynamic_mask_requires_exactly_two_reference_images():
    """每人一张参考图，数量不对直接报错，不生成半残的图。"""
    with pytest.raises(ValueError, match="恰好 2 张"):
        build_dynamic_mask(_spec(char_refs=["char_3_11.png"]))
    with pytest.raises(ValueError, match="恰好 2 张"):
        build_dynamic_mask(_spec(char_refs=["a.png", "b.png", "c.png"]))


def test_dynamic_mask_orders_people_left_to_right():
    """参考图 ↔ 人的对应必须确定：按画面 x 坐标排序，不靠检测返回顺序。"""
    graph = _graph()
    ordered = next(n for n in graph.values() if n["class_type"] == "ImpactSEGSOrderedFilter")
    assert ordered["inputs"]["target"] == "x1"
    assert ordered["inputs"]["order"] is False  # 升序：最左边的人排第一

    picks = [n["inputs"]["picks"] for n in graph.values() if n["class_type"] == "ImpactSEGSPicker"]
    assert picks == ["1", "2"]


def test_dynamic_mask_uses_regional_conditioning_with_own_mask():
    """区域条件（自带 mask）而不是 IPAdapterAdvanced 的 attn_mask——P8 踩过的坑。"""
    graph = _graph()
    regionals = [n for n in graph.values() if n["class_type"] == "IPAdapterRegionalConditioning"]
    assert len(regionals) == 2
    assert not any(n["class_type"] == "IPAdapterAdvanced" for n in graph.values())

    masks = []
    images = []
    for node in regionals:
        assert node["inputs"]["mask"][0] in graph
        assert graph[node["inputs"]["mask"][0]]["class_type"] == "SegsToCombinedMask"
        masks.append(node["inputs"]["mask"][0])
        images.append(node["inputs"]["image"][0])
    assert len(set(masks)) == 2 and len(set(images)) == 2

    # 文本条件取各自那一半的角色描述（31=左、33=右），不是全局那条
    positives = {node["inputs"]["positive"][0] for node in regionals}
    assert positives == {"31", "33"}


def test_dynamic_mask_second_pass_samples_with_ipadapter_model():
    """锁脸段的采样器必须吃 IP-Adapter 改过的模型，且以阶段 1 的高清 latent 为底。"""
    graph = _graph()
    from_params = next(n for n in graph.values() if n["class_type"] == "IPAdapterFromParams")
    samplers = [n for n in graph.values() if n["class_type"] == "KSampler"]
    lock_sampler = next(n for n in samplers if n["inputs"]["model"] == [from_params and next(k for k, v in graph.items() if v is from_params), 0])

    assert lock_sampler["inputs"]["latent_image"] == ["9", 0]  # 阶段 1 的 hires latent
    assert 0 < lock_sampler["inputs"]["denoise"] < 1  # 低强度重采样，不是重画
    assert lock_sampler["inputs"]["positive"] == ["56", 0]


def test_dynamic_mask_combines_params_for_two_references():
    graph = _graph()
    combine = next(n for n in graph.values() if n["class_type"] == "IPAdapterCombineParams")
    regionals = {
        k: v for k, v in graph.items() if v["class_type"] == "IPAdapterRegionalConditioning"
    }
    assert {combine["inputs"]["params_1"][0], combine["inputs"]["params_2"][0]} == set(regionals)


def test_infer_mode_recognises_dynamic_mask():
    assert assets.infer_mode(_graph()) == "dynamic_mask"
    assert assets.infer_mode({"7": {"class_type": "KSampler"}}) == "txt2img"


@pytest.mark.asyncio
async def test_two_person_shot_prefers_dynamic_mask_asset(db_session_factory):
    """双人镜出图：dynamic_mask 资产启用时优先于 hires_regions。"""
    from app.models.tables import Asset, Project

    async with db_session_factory() as db:
        project = Project(name="P10", idea="锁脸", status="draft")
        db.add(project)
        await db.flush()
        await db.refresh(project)

        regions = await assets.create_workflow(
            db, project_id=project.id, name="区域版", kind="shot", mode="hires_regions",
            spec={"model": {"loader": "DiffusersLoader", "model_path": "anything-v5"}},
            graph={"31": {"class_type": "ConditioningSetArea", "inputs": {}},
                   "34": {"class_type": "ConditioningCombine", "inputs": {}}},
        )
        dyn = await assets.create_workflow(
            db, project_id=project.id, name="动态mask版", kind="shot", mode="dynamic_mask",
            spec=_spec(),
            graph=_graph(),
        )
        await assets.set_active(db, regions, True)
        await db.commit()

        picked = await assets.resolve_for_generation(db, project.id, "shot", people=2)
        assert picked.name == "区域版"  # dynamic_mask 的参考图还不存在 → 跳过

        # 把两张参考图的资产补上 → dynamic_mask 就能用了
        refs = []
        for char_id in (3, 4):
            asset = Asset(
                project_id=project.id, kind="character", ref_id=char_id,
                file_path=f"data/assets/1/char_{char_id}.png", prompt="p", seed=1,
            )
            db.add(asset)
            await db.flush()
            await db.refresh(asset)
            refs.append(f"char_{char_id}_{asset.id}.png")
        dyn.spec = {**dyn.spec, "char_refs": refs}
        await db.flush()
        await assets.set_active(db, dyn, True)
        await db.commit()

        picked = await assets.resolve_for_generation(db, project.id, "shot", people=2)
        assert picked.name == "动态mask版"
