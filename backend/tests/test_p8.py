"""P8 角色一致性：出图时把角色基准图作为 IP-Adapter 参考注入已渲染的工作流。"""
from app.services.image_service import inject_character_ref


def _graph():
    return {
        "3": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": "{{seed}}"}},
        "9": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": "{{seed}}"}},
        "12": {"class_type": "FaceDetailer", "inputs": {"model": ["3", 0], "image": ["10", 0]}},
    }


def test_inject_character_ref_rewires_every_model_consumer():
    """采样与修脸都要接参考图，否则二次采样/修脸会用回无参考的模型，脸又漂回去。"""
    graph = inject_character_ref(_graph(), "char_3_11.png")

    classes = {node["class_type"]: nid for nid, node in graph.items()}
    apply_id = classes["IPAdapterAdvanced"]
    loader_id = classes["IPAdapterUnifiedLoader"]
    image_id = classes["LoadImage"]

    assert graph[image_id]["inputs"]["image"] == "char_3_11.png"
    assert graph[loader_id]["inputs"]["model"] == ["3", 0]
    assert graph[loader_id]["inputs"]["preset"] == "PLUS FACE (portraits)"
    assert graph[apply_id]["inputs"]["ipadapter"] == [loader_id, 1]
    assert graph[apply_id]["inputs"]["image"] == [image_id, 0]
    for node_id in ("7", "9", "12"):
        assert graph[node_id]["inputs"]["model"] == [apply_id, 0]


def test_inject_character_ref_chains_two_references():
    """双人镜头：两个角色各锁一张脸，串成一条 MODEL 链，单个权重压低到 0.4。"""
    graph = inject_character_ref(_graph(), ["su.png", "lin.png"])

    applies = [nid for nid, n in graph.items() if n["class_type"] == "IPAdapterAdvanced"]
    loads = [nid for nid, n in graph.items() if n["class_type"] == "LoadImage"]
    assert len(applies) == 2 and len(loads) == 2
    assert {graph[i]["inputs"]["image"] for i in loads} == {"su.png", "lin.png"}
    assert all(graph[i]["inputs"]["weight"] == 0.55 for i in applies)
    # 链尾接给采样/修脸节点
    tail = graph["7"]["inputs"]["model"]
    assert tail[0] in applies
    assert graph["9"]["inputs"]["model"] == tail and graph["12"]["inputs"]["model"] == tail


def test_inject_character_ref_masks_left_and_right_for_two_people():
    """双人只串联会让两张脸互相污染，必须左右两块 mask 各管半边。"""
    graph = _graph()
    graph["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": 896, "height": 1344, "batch_size": 1},
    }
    out = inject_character_ref(graph, ["su.png", "lin.png"])

    applies = [n for n in out.values() if n["class_type"] == "IPAdapterAdvanced"]
    assert len(applies) == 2
    masks = [a["inputs"].get("attn_mask") for a in applies]
    assert all(m is not None for m in masks)
    assert masks[0] != masks[1]
    # 左半用纯 1 的方 mask，右半靠 MaskComposite 平移
    assert any(n["class_type"] == "MaskComposite" for n in out.values())


def test_inject_character_ref_skips_graph_without_sampler():
    """没有采样节点的图原样返回，不能因为注入把图弄坏。"""
    graph = {"3": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}
    assert inject_character_ref(graph, "x.png") == graph


def test_inject_character_ref_avoids_id_collision():
    """模板已占用 90~92 时要顺延，不能覆盖别人的节点。"""
    graph = _graph()
    graph["90"] = {"class_type": "PreviewImage", "inputs": {"images": ["10", 0]}}
    out = inject_character_ref(graph, "x.png")
    assert out["90"]["class_type"] == "PreviewImage"
    assert any(n["class_type"] == "IPAdapterAdvanced" for k, n in out.items() if k != "90")
