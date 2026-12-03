"""P6.2：工作流资产导出 ComfyUI 界面格式（API 图 → nodes/links/widgets_values）。

只验结构自洽：节点 id 全 int、连线两端槽位/类型对得上、widgets 顺序按 /object_info
（KSampler.seed 后面要跟一个 "fixed" 控制值），数值占位符要变成真实数字。
"""
import pytest

from app.comfy.ui_export import to_ui_workflow
from app.forge.builder import build_hires
from app.main import app
from tests.fakes import load_object_info

_SPEC = {
    "model": {"loader": "CheckpointLoaderSimple", "model_path": "animagine-xl-4.0.safetensors"},
    "width": 832, "height": 1216, "steps": 26, "cfg": 5.0,
    "face_detail": True, "hand_detail": True,
}


def _object_info() -> dict:
    oi = load_object_info()
    oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = [
        "animagine-xl-4.0.safetensors"
    ]
    return oi


def _export(**over):
    graph = build_hires({**_SPEC, **over})
    return graph, to_ui_workflow(graph, _object_info(), numeric={"seed": 7, "width": 832, "height": 1216})


def _by_type(ui: dict, cls: str) -> list[dict]:
    return [n for n in ui["nodes"] if n["type"] == cls]


def test_ui_export_nodes_are_int_ids_and_cover_every_graph_node():
    graph, ui = _export()
    assert len(ui["nodes"]) == len(graph)
    assert all(isinstance(n["id"], int) for n in ui["nodes"])
    assert ui["last_node_id"] == max(n["id"] for n in ui["nodes"])
    assert ui["version"] == 0.4 and ui["nodes"] and ui["links"]


def test_ui_export_links_match_slots_and_types():
    graph, ui = _export()
    nodes = {n["id"]: n for n in ui["nodes"]}
    assert ui["last_link_id"] == len(ui["links"])
    for link_id, src, src_slot, tgt, tgt_slot, link_type in ui["links"]:
        target = nodes[tgt]
        source = nodes[src]
        assert target["inputs"][tgt_slot]["link"] == link_id
        assert source["outputs"][src_slot]["type"] == link_type
        assert link_id in source["outputs"][src_slot]["links"]


def test_ui_export_widgets_follow_object_info_order():
    _, ui = _export()
    samplers = sorted(_by_type(ui, "KSampler"), key=lambda n: n["id"])
    base, hires = samplers
    # seed 是 INT 且 /object_info 带 control_after_generate → 后面必须跟 "fixed"
    assert base["widgets_values"][:2] == [7, "fixed"]
    assert base["widgets_values"][2:4] == [26, 5.0]
    assert hires["widgets_values"][2] == 12 and hires["widgets_values"][-1] == 0.5
    latent = _by_type(ui, "EmptyLatentImage")[0]
    assert latent["widgets_values"] == [832, 1216, 1]  # 占位符变成了 int
    prompts = {n["id"]: n["widgets_values"][0] for n in _by_type(ui, "CLIPTextEncode")}
    assert "{{prompt}}" in prompts.values()  # 文案占位符原样保留，方便人工改


def test_ui_export_detailer_keeps_bool_and_seed_types():
    _, ui = _export()
    detailers = _by_type(ui, "FaceDetailer")
    assert len(detailers) == 2  # 修脸 + 修手
    for node in detailers:
        assert len(node["widgets_values"]) >= 20
        assert isinstance(node["widgets_values"][1], bool)  # guide_size_for
        # seed 后面必须跟控制值：object_info 没声明，但前端按名字补（不补就整体错位）
        assert node["widgets_values"][3:5] == [7, "fixed"]


def test_ui_export_rejects_invalid_graph():
    graph = build_hires(_SPEC)
    del graph["3"]
    with pytest.raises(ValueError, match="无法导出"):
        to_ui_workflow(graph, _object_info())


async def test_ui_export_endpoint_returns_attachment(client):
    oi = _object_info()

    class _StubComfy:
        async def object_info(self):
            return oi

    from app.comfy.client import get_comfy

    app.dependency_overrides[get_comfy] = lambda: _StubComfy()
    created = await client.post(
        "/api/workflows",
        json={
            "name": "导出测试",
            "kind": "shot",
            "mode": "hires",
            "spec": {k: v for k, v in _SPEC.items() if k not in ("face_detail", "hand_detail")},
        },
    )
    assert created.status_code == 201, created.text
    wid = created.json()["id"]
    resp = await client.get(f"/api/workflows/{wid}/ui.json")
    assert resp.status_code == 200, resp.text
    assert "filename*=UTF-8''" in resp.headers["content-disposition"]
    body = resp.json()
    assert isinstance(body["nodes"], list) and body["nodes"]
    assert body["nodes"][0]["type"]
