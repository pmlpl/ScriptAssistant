"""P3 协议层：validator（对照真实节点规格）、templates（占位符渲染/读写）、client（离线/异常/wait）。"""
import json
from pathlib import Path

import httpx
import pytest

from app.comfy import templates as T
from app.comfy.client import ComfyClient, ComfyError, ComfyJobError, ComfyOffline
from app.comfy.validator import validate_workflow
from app.forge.builder import build_txt2img
from tests.fakes import PNG_1X1, load_object_info


def _oi(**enums) -> dict:
    oi = load_object_info()
    oi["DiffusersLoader"]["input"]["required"]["model_path"][0] = enums.get("diffusers", ["anything-v5"])
    oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = enums.get("checkpoints", [])
    return oi


def _spec(**over) -> dict:
    return {
        "model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
        "width": 512, "height": 768, "steps": 28, "cfg": 7.0,
        "sampler": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0,
        "positive_prefix": "masterpiece", "negative": "lowres", **over,
    }


def _rendered(**over) -> dict:
    return T.render(build_txt2img(_spec(**over)), prompt="1girl", negative="lowres", seed=7, width=512, height=768)


# ---- validator ----
def test_validator_accepts_builder_output_against_real_node_specs():
    assert validate_workflow(_rendered(), _oi()) == []


def test_validator_flags_unknown_node_and_missing_required():
    wf = _rendered()
    wf["42"] = {"class_type": "NoSuchNode", "inputs": {}}
    wf["10"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "x"}}  # 缺 clip
    errors = validate_workflow(wf, _oi())
    assert any("未知节点" in e and "NoSuchNode" in e for e in errors)
    assert any("[10] CLIPTextEncode 缺必填输入 'clip'" in e for e in errors)


def test_validator_flags_bad_links_slot_and_type():
    wf = _rendered()
    wf["7"]["inputs"]["model"] = ["4", 0]  # CLIPTextEncode 输出 CONDITIONING，喂给 MODEL
    wf["8"]["inputs"]["vae"] = ["3", 9]  # 槽位越界
    wf["9"]["inputs"]["images"] = ["99", 0]  # 源不存在
    errors = validate_workflow(wf, _oi())
    assert any("类型不匹配" in e for e in errors)
    assert any("槽位 9 越界" in e for e in errors)
    assert any("不存在的节点 '99'" in e for e in errors)


def test_validator_flags_enum_values_and_ranges():
    wf = _rendered(sampler="euler_xyz")
    wf["6"]["inputs"]["width"] = 511  # 不满足步长 8
    wf["6"]["inputs"]["height"] = 999999  # 超上限
    wf["7"]["inputs"]["steps"] = "20"  # 类型错
    errors = validate_workflow(wf, _oi())
    assert any("枚举值 'euler_xyz'" in e for e in errors)
    assert any("步长" in e for e in errors)
    assert any("高于最大值" in e for e in errors)
    assert any("KSampler.steps 需要 INT" in e for e in errors)


def test_validator_model_must_be_in_local_list():
    errors = validate_workflow(_rendered(model={"loader": "DiffusersLoader", "model_path": "ghost"}), _oi())
    assert any("枚举值 'ghost'" in e and "可选" in e for e in errors)
    errors = validate_workflow(_rendered(), _oi(diffusers=[]))
    assert any("模型未下载" in e for e in errors)


# ---- templates.render ----
def test_render_converts_placeholders_to_int_and_does_not_mutate_template():
    tpl = build_txt2img(_spec())
    out = T.render(tpl, prompt="1girl, solo", negative="lowres", seed=123456789, width=512, height=768)
    assert out["7"]["inputs"]["seed"] == 123456789 and isinstance(out["7"]["inputs"]["seed"], int)
    assert out["6"]["inputs"] == {"width": 512, "height": 768, "batch_size": 1}
    assert out["4"]["inputs"]["text"] == "1girl, solo"
    assert tpl["4"]["inputs"]["text"] == "{{prompt}}"  # 原模板未改
    assert json.dumps(out).count("{{") == 0


def test_render_rejects_missing_and_unknown_placeholders():
    tpl = build_txt2img(_spec())
    with pytest.raises(ValueError, match="缺少参数"):
        T.render(tpl, prompt="x", negative="y", seed=1, width=512)  # 缺 height
    tpl["4"]["inputs"]["text"] = "{{prompt}} {{style}}"
    with pytest.raises(ValueError, match="未知占位符"):
        T.render(tpl, prompt="x", negative="y", seed=1, width=512, height=768)


def test_template_save_list_load_roundtrip_and_name_safety(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "WORKFLOWS_DIR", tmp_path / "workflows")
    assert T.list_templates() == []
    d = _spec()
    path = T.save_template("character", "character", "lite", d, build_txt2img(d), "lowres")
    assert path.exists() and Path(path).name == "character.json"
    assert [t["name"] for t in T.list_templates()] == ["character"]
    tpl = T.load_template("character")
    assert tpl.kind == "character" and tpl.decision["sampler"] == "dpmpp_2m"
    assert tpl.workflow["3"]["class_type"] == "DiffusersLoader"
    with pytest.raises(FileNotFoundError):
        T.load_template("nope")
    with pytest.raises(ValueError):
        T.save_template("../evil", "shot", "lite", d, {}, "")


# ---- client（用 httpx.MockTransport 替换底层连接；ComfyClient 其余逻辑原样）----
def _client(handler, **kw) -> ComfyClient:
    c = ComfyClient(base_url="http://127.0.0.1:8188", http_timeout=5.0, **kw)
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=c.base_url)
    return c


async def test_client_offline_maps_to_comfy_offline():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    c = _client(handler)
    with pytest.raises(ComfyOffline):
        await c.system_stats()
    with pytest.raises(ComfyOffline):
        await c.queue_prompt({})
    await c.aclose()


async def test_client_queue_prompt_requires_prompt_id_and_reports_400():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/prompt" and json.loads(request.content)["prompt"].get("bad"):
            return httpx.Response(400, json={"error": {"message": "invalid"}, "node_errors": {"1": "x"}})
        if request.url.path == "/prompt" and json.loads(request.content)["prompt"].get("no_id"):
            return httpx.Response(200, json={"number": 1})
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "abc", "number": 1})
        return httpx.Response(404)

    c = _client(handler)
    assert await c.queue_prompt({"3": {}}) == "abc"
    assert calls[0].headers["content-type"] == "application/json"
    with pytest.raises(ComfyError, match="400"):
        await c.queue_prompt({"bad": True})
    with pytest.raises(ComfyError, match="prompt_id"):
        await c.queue_prompt({"no_id": True})
    with pytest.raises(ComfyError):
        await c.history("zzz")  # 404 → ComfyError
    await c.aclose()


async def test_client_wait_polls_until_done_and_returns_images():
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.url.path.startswith("/history/"):
            polls += 1
            if polls < 3:
                return httpx.Response(200, json={})  # 还在队列
            return httpx.Response(200, json={
                "pid": {"outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "temp"}]}},
                        "status": {"status_str": "success", "completed": True}}
            })
        if request.url.path == "/view":
            assert request.url.params["type"] == "temp"
            return httpx.Response(200, content=PNG_1X1)
        return httpx.Response(404)

    c = _client(handler, poll_interval=0.01)
    ticks = []
    images = await c.wait("pid", on_progress=ticks.append)
    assert polls == 3 and images[0]["filename"] == "a.png" and len(ticks) == 2
    assert await c.view(images[0]) == PNG_1X1
    await c.aclose()


async def test_client_wait_returns_final_output_node_first():
    """多段工作流（dynamic_mask 阶段1预览 12 / 阶段2成图 59）必须先返回最终那张。

    否则出图链路会存下阶段 1 的图——阶段 2 的锁脸结果根本没进资产（实测踩过）。
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={"pid": {"outputs": {
                "12": {"images": [{"filename": "stage1.png", "subfolder": "", "type": "temp"}]},
                "59": {"images": [{"filename": "stage2.png", "subfolder": "", "type": "temp"}]},
            }, "status": {"status_str": "success", "completed": True}}})
        return httpx.Response(404)

    c = _client(handler, poll_interval=0.01)
    images = await c.wait("pid")
    assert [i["filename"] for i in images] == ["stage2.png", "stage1.png"]
    await c.aclose()


async def test_client_wait_raises_job_error_and_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/history/err":
            return httpx.Response(200, json={"err": {"outputs": {}, "status": {
                "status_str": "error", "completed": True,
                "messages": [["execution_error", {"node_id": "7", "node_type": "KSampler",
                                                  "exception_message": "CUDA out of memory"}]]}}})
        if request.url.path == "/history/empty":
            return httpx.Response(200, json={"empty": {"outputs": {}, "status": {"status_str": "success"}}})
        return httpx.Response(200, json={})  # 永远在队列

    c = _client(handler, poll_interval=0.01)
    with pytest.raises(ComfyJobError, match="CUDA out of memory"):
        await c.wait("err")
    with pytest.raises(ComfyJobError, match="没有产出图片"):
        await c.wait("empty")
    with pytest.raises(ComfyError, match="出图超时"):
        await c.wait("forever", timeout=0.05)
    await c.aclose()


async def test_client_models_returns_empty_on_404():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    c = _client(handler)
    assert await c.models("nope") == []
    await c.aclose()


def test_comfy_http_error_mapping():
    from fastapi import HTTPException
    from app.comfy.client import comfy_http_error
    assert comfy_http_error(ComfyOffline("x")).status_code == 503
    assert comfy_http_error(ComfyJobError("x")).status_code == 502
    assert comfy_http_error(ComfyError("x")).status_code == 502
    assert comfy_http_error(LookupError("x")).status_code == 409
    assert comfy_http_error(ValueError("x")).status_code == 409
    assert comfy_http_error(RuntimeError("x")).status_code == 500
    assert isinstance(comfy_http_error(ComfyOffline("ComfyUI 未就绪")), HTTPException)
