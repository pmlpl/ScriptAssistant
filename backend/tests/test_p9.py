"""P9 助手自主决策层：环境探查（B1）/ 工作流结构摘要（B3）/ 节点目录（B4）/ 提交自构图（B5）。"""
import httpx
import pytest

from app.comfy.client import ComfyError, _error_details
from app.comfy.inspect import (
    enum_options,
    graph_summary,
    has_person_model,
    model_inventory,
    node_catalog,
)
from app.comfy.validator import validate_workflow
from app.models.tables import Project
from app.services import environment_service as env
from tests import fakes


def _oi():
    return fakes.load_object_info()


def _graph():
    """一份能被实机校验通过的最小 API 图（对照 tests/fixtures/object_info_core.json）。"""
    return {
        "3": {"class_type": "DiffusersLoader", "inputs": {"model_path": "anything-v5"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl", "clip": ["3", 1]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres", "clip": ["3", 1]}},
        "6": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 512, "height": 768, "batch_size": 1},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0], "seed": 1, "steps": 20, "cfg": 7.0,
                "sampler_name": "dpmpp_2m", "scheduler": "karras",
                "positive": ["4", 0], "negative": ["5", 0],
                "latent_image": ["6", 0], "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 2]}},
        "9": {"class_type": "PreviewImage", "inputs": {"images": ["8", 0]}},
    }


async def _project(db):
    p = Project(name="P9项目", idea="探查", status="draft")
    db.add(p)
    await db.flush()
    await db.refresh(p)
    return p


# ---------------- 纯函数：模型清单 / 人物检测判定 ----------------


def test_enum_options_handles_both_comfy_shapes():
    """实机有两种下拉形状：经典枚举与 COMBO 枚举，都要读得出来。"""
    assert enum_options([["a.pt", "b.pt"]]) == ["a.pt", "b.pt"]
    assert enum_options(["COMBO", {"options": ["x.pt"]}]) == ["x.pt"]
    assert enum_options(["COMBO", {"options": []}]) == []
    assert enum_options(["STRING", {}]) is None
    assert enum_options(None) is None


@pytest.mark.asyncio
async def test_model_inventory_reads_loader_enums(fake_comfy):
    """模型清单来自各 Loader 节点的枚举——ultralytics/bbox 没有 /models 端点，只能这么取。"""
    models = model_inventory(await fake_comfy.object_info())
    assert models["checkpoints"] == []
    assert models["diffusers"] == ["anything-v5"]
    assert models["ipadapter"] == [
        "ip-adapter-plus-face_sdxl_vit-h.safetensors",
        "ip-adapter-plus_sdxl_vit-h.safetensors",
    ]
    assert models["clip_vision"] == [
        "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
        "clip_vision_h.safetensors",
    ]
    assert models["ultralytics_bbox"] == [
        "bbox/face_yolov8m.pt",
        "bbox/hand_yolov8s.pt",
        "bbox/yolov8n.pt",
    ]
    assert models["upscale_models"] == []  # COMBO 空列表 = 没装放大模型


def test_has_person_model_ignores_face_and_hand_only():
    """face_/hand_ 专用模型框不出人，不能当成「有人物检测」。"""
    assert has_person_model(["bbox/face_yolov8m.pt", "bbox/hand_yolov8s.pt"]) is False
    assert has_person_model(["bbox/hand_yolov8n.pt"]) is False
    assert has_person_model(["bbox/yolov8n.pt"]) is True          # 通用 COCO 模型含 person 类
    assert has_person_model(["bbox/person_yolov8n.pt"]) is True


# ---------------- 纯函数：图结构摘要 ----------------


def test_graph_summary_separates_links_and_literals():
    """摘要必须说清每个输入是「连到哪个节点」还是「字面值」，模型才能照着重排。"""
    out = graph_summary(_graph())
    node = next(n for n in out["nodes"] if n["id"] == "7")
    assert node["linked"]["model"] == {"from_node": "3", "from_slot": 0}
    assert node["values"]["sampler_name"] == "dpmpp_2m"
    assert "model" not in node["values"]
    assert out["node_count"] == 7


def test_graph_summary_single_node_lookup():
    """要参数时按节点 id 单查，不用把整张图塞回上下文。"""
    out = graph_summary(_graph(), node_id="4")
    assert out["node"]["class_type"] == "CLIPTextEncode"
    assert out["node"]["inputs"]["clip"] == {"from_node": "3", "from_slot": 1}
    assert "7" in out["consumers"]  # 7 的 positive 接的是 4
    missing = graph_summary(_graph(), node_id="99")
    assert "error" in missing


def test_graph_summary_marks_region_structure():
    """区域采样结构要能被看见——诊断「双人锁脸失败」全靠它。"""
    graph = _graph()
    graph["30"] = {
        "class_type": "ConditioningSetArea",
        "inputs": {"conditioning": ["4", 0], "width": 256, "height": 768, "x": 0, "y": 0, "strength": 0.75},
    }
    out = graph_summary(graph)
    assert any("ConditioningSetArea" in s for s in out["structure"])
    assert any("区域条件合并" in s for s in out["structure"]) is False  # 图里没有 Combine
    assert any("IP-Adapter" in s for s in out["structure"]) is False


# ---------------- 纯函数：节点目录 ----------------


def test_node_catalog_filters_by_keyword():
    out = node_catalog(_oi(), keyword="ipadapter")
    assert out["matched"] >= 3
    names = {n["class_type"] for n in out["nodes"]}
    assert "IPAdapterAdvanced" in names
    adv = next(n for n in out["nodes"] if n["class_type"] == "IPAdapterAdvanced")
    assert "attn_mask" in adv["optional"]
    assert adv["outputs"] == ["MODEL"]


def test_node_catalog_without_keyword_lists_categories_only():
    """实机 1300+ 节点，不给关键词只给分类统计，别把上下文撑爆。"""
    out = node_catalog(_oi())
    assert out["total_nodes"] == len(_oi())
    assert out["categories"]
    assert "nodes" not in out


# ---------------- 校验器：COMBO 枚举 ----------------


def test_validator_checks_combo_enum_values():
    """COMBO 枚举（下拉）也要校验，否则自构图能塞进不存在的模型名。"""
    oi = _oi()
    graph = {
        "1": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "不存在的放大模型.pt"}}
    }
    errors = validate_workflow(graph, oi)
    assert errors and "不在清单" in errors[0]

    ok = {"1": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "x.pt"}}}
    # 实机选项为空 → 任何取值都该被拒
    assert validate_workflow(ok, oi)


# ---------------- 异步：B1 环境探查 ----------------


@pytest.mark.asyncio
async def test_inspect_environment_reports_gap_for_missing_person_model(
    db_session_factory, fake_comfy, tmp_path, monkeypatch
):
    """B1 验收：环境必须如实报出「缺人物检测模型」，且 GPU/模型清单与实机一致。"""
    from app.config import settings
    from app.comfy import templates as templates_mod

    class _NoPersonModel(fakes.FakeComfy):
        """只有脸/手检测模型的环境（P10 装 yolov8n.pt 之前的状态）。"""

        async def object_info(self):
            oi = await super().object_info()
            oi["UltralyticsDetectorProvider"]["input"]["required"]["model_name"][0] = [
                "bbox/face_yolov8m.pt",
                "bbox/hand_yolov8s.pt",
            ]
            return oi

    packs = tmp_path / "custom_nodes" / "ComfyUI-Impact-Pack"
    packs.mkdir(parents=True)
    monkeypatch.setattr(settings, "comfyui_dir", str(tmp_path), raising=False)
    monkeypatch.setattr(templates_mod, "WORKFLOWS_DIR", tmp_path / "workflows")

    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.inspect_environment(db, project, _NoPersonModel())

    assert "RTX 3060" in out["gpu"]["name"]
    assert out["gpu"]["vram_total_gb"] == 6.0
    assert out["node_packs"] == ["ComfyUI-Impact-Pack"]
    assert out["models"]["ultralytics_bbox"] == ["bbox/face_yolov8m.pt", "bbox/hand_yolov8s.pt"]
    assert any("人物检测模型" in g for g in out["gaps"])
    assert any("IP-Adapter" in c for c in out["can_do"])
    assert out["project"]["character_refs"] == []


@pytest.mark.asyncio
async def test_inspect_environment_has_no_person_gap_once_model_installed(
    db_session_factory, fake_comfy, tmp_path, monkeypatch
):
    """P10 装了通用检测模型后，「缺人物检测模型」这条缺口就该消失。"""
    from app.config import settings
    from app.comfy import templates as templates_mod

    monkeypatch.setattr(settings, "comfyui_dir", str(tmp_path), raising=False)
    monkeypatch.setattr(templates_mod, "WORKFLOWS_DIR", tmp_path / "workflows")

    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.inspect_environment(db, project, fake_comfy)

    assert "bbox/yolov8n.pt" in out["models"]["ultralytics_bbox"]
    assert not any("人物检测模型" in g for g in out["gaps"])


@pytest.mark.asyncio
async def test_inspect_environment_lists_character_reference_names(
    db_session_factory, fake_comfy, tmp_path, monkeypatch
):
    """角色参考图要报出 ComfyUI input 文件名——自构图里的 LoadImage 要靠它。"""
    from app.config import settings
    from app.comfy import templates as templates_mod
    from app.models.tables import Asset, Character

    monkeypatch.setattr(settings, "comfyui_dir", str(tmp_path), raising=False)
    monkeypatch.setattr(templates_mod, "WORKFLOWS_DIR", tmp_path / "workflows")

    async with db_session_factory() as db:
        project = await _project(db)
        char = Character(project_id=project.id, name="苏晴", anchor="黑发")
        db.add(char)
        await db.flush()
        await db.refresh(char)
        asset = Asset(
            project_id=project.id, kind="character", ref_id=char.id,
            file_path="data/assets/x.png", prompt="p", seed=1,
        )
        db.add(asset)
        await db.flush()
        await db.refresh(asset)
        char.portrait_asset_id = asset.id
        await db.flush()

        out = await env.inspect_environment(db, project, fake_comfy)

    ref = out["project"]["character_refs"][0]
    assert ref["comfy_input_name"] == f"char_{char.id}_{asset.id}.png"
    assert ref["is_portrait"] is True


# ---------------- 异步：B3 读工作流 ----------------


@pytest.mark.asyncio
async def test_read_workflow_returns_structure_summary(db_session_factory):
    """B3：只给结构摘要，不给全量 JSON；区域采样结构要看得见。"""
    from app.services import workflow_assets as assets

    async with db_session_factory() as db:
        project = await _project(db)
        wf = await assets.create_workflow(
            db, project_id=project.id, name="双人区域", kind="shot",
            spec={"model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
                  "width": 896, "height": 1344, "steps": 26, "cfg": 5.0,
                  "sampler": "dpmpp_2m", "scheduler": "karras"},
            graph=_graph(),
        )
        await db.commit()
        out = await env.read_workflow(db, project, {"workflow_id": wf.id})

    assert out["source"] == "workflow_asset"
    assert out["spec"]["width"] == 896 and out["spec"]["sampler"] == "dpmpp_2m"
    assert out["node_count"] == 7
    assert "workflow" not in out  # 不返回全量 JSON


@pytest.mark.asyncio
async def test_read_workflow_reports_unknown_asset(db_session_factory):
    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.read_workflow(db, project, {"workflow_id": 999})
    assert "error" in out


# ---------------- 异步：B5 提交自构图的护栏 ----------------


@pytest.mark.asyncio
async def test_submit_workflow_creates_new_asset_and_image(
    db_session_factory, fake_comfy, tmp_path, monkeypatch
):
    """成功路径：新建资产 + 存图 + 返回图片地址；不动任何已有模板。"""
    from app.services import image_service

    monkeypatch.setattr(image_service, "BACKEND_DIR", tmp_path)
    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.submit_workflow(
            db, project, {"name": "自构图试验", "graph": _graph()}, fake_comfy
        )
        await db.commit()

    assert out["ok"] is True
    assert out["workflow_status"] == "draft"  # 新建即 draft，不自动顶掉 active
    assert out["url"].startswith("/api/assets/")
    assert fake_comfy.submitted[-1]["9"]["class_type"] == "PreviewImage"
    assert (tmp_path / "data" / "assets" / "1").exists()


@pytest.mark.asyncio
async def test_submit_workflow_rejects_unknown_node_type(db_session_factory, fake_comfy):
    """护栏 3：class_type 必须在实机 /object_info 里，否则不提交。"""
    graph = _graph()
    graph["99"] = {"class_type": "ComfyUI_NotInstalled", "inputs": {}}
    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.submit_workflow(db, project, {"name": "非法图", "graph": graph}, fake_comfy)
    assert "error" in out and out["unknown_nodes"] == ["ComfyUI_NotInstalled"]
    assert not fake_comfy.submitted


@pytest.mark.asyncio
async def test_submit_workflow_rejects_invalid_graph(db_session_factory, fake_comfy):
    """护栏 2：缺必填输入的图不提交。"""
    graph = _graph()
    del graph["4"]["inputs"]["clip"]
    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.submit_workflow(db, project, {"name": "缺输入", "graph": graph}, fake_comfy)
    assert "validation_errors" in out
    assert not fake_comfy.submitted


@pytest.mark.asyncio
async def test_submit_workflow_requires_output_node(db_session_factory, fake_comfy):
    """没有输出节点的图 ComfyUI 不会出图，提前拦。"""
    graph = _graph()
    del graph["9"]
    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.submit_workflow(db, project, {"name": "无输出", "graph": graph}, fake_comfy)
    assert "输出节点" in out["error"]
    assert not fake_comfy.submitted


@pytest.mark.asyncio
async def test_submit_workflow_refuses_to_overwrite_existing_asset(
    db_session_factory, fake_comfy, tmp_path, monkeypatch
):
    """护栏 1：同名资产不能覆盖——只能新建。"""
    from app.services import image_service

    monkeypatch.setattr(image_service, "BACKEND_DIR", tmp_path)
    async with db_session_factory() as db:
        project = await _project(db)
        first = await env.submit_workflow(
            db, project, {"name": "同名资产", "graph": _graph()}, fake_comfy
        )
        await db.commit()
        second = await env.submit_workflow(
            db, project, {"name": "同名资产", "graph": _graph()}, fake_comfy
        )

    assert first["ok"] is True
    assert "同名" in second["error"]
    assert len(fake_comfy.submitted) == 1  # 第二次根本没提交


@pytest.mark.asyncio
async def test_submit_workflow_rejects_unfilled_placeholders(db_session_factory, fake_comfy):
    """底稿的图带 {{prompt}}/{{seed}} 占位符，不填实值会被 ComfyUI 拒——提前拦。"""
    graph = _graph()
    graph["4"]["inputs"]["text"] = "{{prompt}}"
    graph["7"]["inputs"]["seed"] = "{{seed}}"
    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.submit_workflow(db, project, {"name": "带占位符", "graph": graph}, fake_comfy)
    assert "占位符" in out["error"]
    assert "{{prompt}}" in out["placeholders"]
    assert not fake_comfy.submitted


@pytest.mark.asyncio
async def test_submit_workflow_reports_node_errors_on_failure(db_session_factory, fake_comfy):
    """护栏 4：ComfyUI 报错必须把 node_errors 原样带回。"""

    class _FailComfy(fakes.FakeComfy):
        async def queue_prompt(self, workflow):
            raise ComfyError(
                "ComfyUI POST /prompt → 400: 节点 KSampler：类型不匹配",
                details={
                    "node_errors": {
                        "7": {"class_type": "KSampler", "errors": [{"message": "类型不匹配"}]}
                    }
                },
            )

    async with db_session_factory() as db:
        project = await _project(db)
        out = await env.submit_workflow(
            db, project, {"name": "会失败的图", "graph": _graph()}, _FailComfy()
        )

    assert "error" in out
    assert "7" in out["node_errors"]
    assert out["node_errors"]["7"]["class_type"] == "KSampler"


def test_error_details_keeps_node_errors_structure():
    """ComfyUI 的 400 体里 node_errors 是结构化的，不能只剩一句人话。"""
    resp = httpx.Response(
        400,
        json={
            "error": {"message": "Prompt outputs failed validation"},
            "node_errors": {"7": {"class_type": "KSampler", "errors": [{"message": "类型不匹配"}]}},
        },
    )
    details = _error_details(resp)
    assert "7" in details["node_errors"]
    assert details["error"]["message"]


# ---------------- 支撑修复：检测模型落盘目录 ----------------


def test_detector_models_land_in_comfyui_instance_dir(tmp_path, monkeypatch):
    """检测模型必须落 ComfyUI **实例**目录：Impact Subpack 只注册那里。

    实机日志：[Impact Subpack] ultralytics_bbox: <实例目录>\\models\\ultralytics\\bbox
    下到共享目录的检测模型 ComfyUI 认不出（P7 的 hand_yolov8n.pt 就白下了）。
    """
    from app.config import settings
    from app.services import installs

    monkeypatch.setattr(settings, "comfyui_dir", str(tmp_path / "instance"), raising=False)
    monkeypatch.setattr(settings, "comfyui_models_dir", str(tmp_path / "shared"), raising=False)

    assert installs._model_dest_dir("ultralytics/bbox") == (
        tmp_path / "instance" / "models" / "ultralytics" / "bbox"
    )
    assert installs._model_dest_dir("ultralytics/segm") == (
        tmp_path / "instance" / "models" / "ultralytics" / "segm"
    )
    assert installs._model_dest_dir("checkpoints") == tmp_path / "shared" / "checkpoints"
    assert installs._model_dest_dir("ipadapter") == tmp_path / "shared" / "ipadapter"
