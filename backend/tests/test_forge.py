"""P3 工作流工坊：档位/清单、构建器、决策层（Rule 零成本 / LLM 走 FakeLLM）、编排、下载器（MockTransport）。"""
import json

import httpx
import pytest

from app.comfy.validator import validate_workflow
from app.forge.builder import build_txt2img
from app.forge.catalog import LITE_TIER, MID_TIER, catalog_for, hardware_tier
from app.forge.decider import LLMDecider, RuleDecider, build_context
from app.forge.downloader import DownloadError, Downloader, NeedsToken
from tests.fakes import load_object_info


# ---- 档位 / 清单 ----
def test_hardware_tier_follows_docs_threshold():
    assert hardware_tier(6 * 1024**3) == LITE_TIER
    assert hardware_tier(8 * 1024**3) == LITE_TIER
    assert hardware_tier(12 * 1024**3) == MID_TIER
    assert {e["tier"] for e in catalog_for(LITE_TIER)} == {LITE_TIER}
    assert all("positive_prefix" in e and "negative" in e for e in catalog_for(LITE_TIER))
    # P4.9：轻量档也有 SDXL 动漫模型（单文件权重），每条都标了架构
    lite = {e["id"]: e for e in catalog_for(LITE_TIER)}
    assert lite["animagine-xl-4.0"]["arch"] == "sdxl"
    assert lite["animagine-xl-4.0"]["single_files"] == ["animagine-xl-4.0.safetensors"]
    assert lite["anything-v5"]["arch"] == "sd15"
    assert all(e.get("arch") in ("sd15", "sdxl") for e in catalog_for(LITE_TIER))


# ---- 构建器 ----
def test_builder_picks_loader_input_name_and_rejects_unknown():
    g = build_txt2img({"model": {"loader": "CheckpointLoaderSimple", "model_path": "x.safetensors"}})
    assert g["3"] == {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "x.safetensors"}}
    g = build_txt2img({"model": {"loader": "DiffusersLoader", "model_path": "anything-v5"}})
    assert g["3"]["inputs"] == {"model_path": "anything-v5"}
    assert g["9"]["class_type"] == "PreviewImage"  # 不往 ComfyUI output 目录堆图
    with pytest.raises(ValueError):
        build_txt2img({"model": {"loader": "MagicLoader"}})


def test_builder_hires_is_two_stage_with_freeu_and_validates():
    from app.comfy.templates import render
    from app.forge.builder import build_hires

    spec = {
        "model": {"loader": "CheckpointLoaderSimple", "model_path": "animagine-xl-4.0.safetensors"},
        "steps": 26, "cfg": 5.0, "upscale_by": 1.5, "hires_steps": 12, "hires_denoise": 0.45,
    }
    g = build_hires(spec)
    assert g["20"]["class_type"] == "FreeU_V2" and g["7"]["inputs"]["model"] == ["20", 0]
    assert g["8"]["class_type"] == "LatentUpscaleBy" and g["8"]["inputs"]["scale_by"] == 1.5
    assert g["9"]["inputs"]["latent_image"] == ["8", 0]  # 二段吃放大后的 latent
    assert g["9"]["inputs"]["denoise"] == 0.45 and g["9"]["inputs"]["steps"] == 12
    assert g["7"]["inputs"]["denoise"] == 1.0  # 基础段仍是全量去噪
    assert g["11"]["class_type"] == "PreviewImage"

    oi = load_object_info()
    oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = ["animagine-xl-4.0.safetensors"]
    wf = render(g, prompt="p", negative="n", seed=1, width=832, height=1216)
    assert validate_workflow(wf, oi) == []


def test_builder_hires_freeu_can_be_disabled():
    from app.forge.builder import build_hires

    g = build_hires({"model": {"loader": "DiffusersLoader", "model_path": "anything-v5"}, "freeu": False})
    assert "20" not in g and g["7"]["inputs"]["model"] == ["3", 0]


def test_builder_hires_regions_splits_canvas_and_validates():
    """区域条件：左右各一半，两个角色分开编码后合并（双人镜头的解法）。"""
    from app.comfy.templates import render
    from app.forge.builder import build_hires

    spec = {
        "model": {"loader": "CheckpointLoaderSimple", "model_path": "animagine-xl-4.0.safetensors"},
        "width": 832, "height": 1216, "steps": 26, "cfg": 5.0,
    }
    g = build_hires(spec, regions=True)
    assert g["31"]["inputs"]["width"] == 416 and g["31"]["inputs"]["x"] == 0
    assert g["33"]["inputs"]["x"] == 416 and g["33"]["inputs"]["width"] == 416
    assert g["34"]["inputs"]["conditioning_2"] == ["31", 0]
    assert g["35"]["inputs"]["conditioning_2"] == ["33", 0]
    assert g["7"]["inputs"]["positive"] == ["35", 0]  # 采样吃合并后的条件
    assert g["9"]["inputs"]["positive"] == ["35", 0]

    oi = load_object_info()
    oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = ["animagine-xl-4.0.safetensors"]
    wf = render(g, prompt="p", prompt2="1girl", prompt3="1boy", negative="n",
                seed=1, width=832, height=1216)
    assert validate_workflow(wf, oi) == []


def test_builder_face_detail_appends_detailer_after_decode():
    """P6.1：开了 face_detail 才接 FaceDetailer，预览吃修脸后的图；能通过 /object_info 校验。"""
    from app.comfy.templates import render
    from app.forge.builder import build_hires, build_txt2img

    base = {
        "model": {"loader": "CheckpointLoaderSimple", "model_path": "animagine-xl-4.0.safetensors"},
        "width": 832, "height": 1216, "steps": 26, "cfg": 5.0,
    }
    plain = build_hires(base)
    assert "41" not in plain and plain["11"]["inputs"]["images"] == ["10", 0]

    spec = {**base, "face_detail": True, "face_denoise": 0.35}
    g = build_hires(spec)
    assert g["41"]["class_type"] == "FaceDetailer"
    assert g["41"]["inputs"]["image"] == ["10", 0]  # 接在解码之后
    assert g["41"]["inputs"]["denoise"] == 0.35
    assert g["41"]["inputs"]["bbox_detector"] == ["40", 0]
    assert g["40"]["inputs"]["model_name"] == "bbox/face_yolov8m.pt"
    assert g["11"]["inputs"]["images"] == ["41", 0]

    t2i = build_txt2img(spec)
    assert t2i["41"]["inputs"]["image"] == ["8", 0] and t2i["9"]["inputs"]["images"] == ["41", 0]

    oi = load_object_info()
    oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = ["animagine-xl-4.0.safetensors"]
    wf = render(g, prompt="p", negative="n", seed=1, width=832, height=1216)
    assert validate_workflow(wf, oi) == []


def test_builder_hand_detail_chains_after_face():
    """P6.1b：修手段接在修脸之后（FaceDetailer 节点复用，只换 hand 检测模型）。"""
    from app.comfy.templates import render
    from app.forge.builder import build_hires

    spec = {
        "model": {"loader": "CheckpointLoaderSimple", "model_path": "animagine-xl-4.0.safetensors"},
        "width": 832, "height": 1216, "steps": 26, "cfg": 5.0,
        "face_detail": True, "hand_detail": True, "hand_denoise": 0.5,
    }
    g = build_hires(spec)
    assert g["40"]["inputs"]["model_name"] == "bbox/face_yolov8m.pt"
    assert g["42"]["inputs"]["model_name"] == "bbox/hand_yolov8s.pt"
    assert g["43"]["inputs"]["image"] == ["41", 0]  # 手接在脸的输出上
    assert g["43"]["inputs"]["denoise"] == 0.5
    assert g["11"]["inputs"]["images"] == ["43", 0]

    only_hand = build_hires({**spec, "face_detail": False})
    assert "41" not in only_hand and only_hand["43"]["inputs"]["image"] == ["10", 0]

    oi = load_object_info()
    oi["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0] = ["animagine-xl-4.0.safetensors"]
    for graph in (g, only_hand):
        wf = render(graph, prompt="p", negative="n", seed=1, width=832, height=1216)
        assert validate_workflow(wf, oi) == []


# ---- 决策层 ----
def _ctx(local=None, **over):
    over.setdefault("kind", "character")
    return build_context(
        tier=LITE_TIER, vram_total=6 * 1024**3,
        local_models=local if local is not None else [
            {"id": "anything-v5", "model_path": "anything-v5", "loader": "DiffusersLoader", "folder": "diffusers", "style": "anime"}
        ],
        samplers=["euler", "dpmpp_2m"], schedulers=["karras", "normal"], **over,
    )


async def test_rule_decider_is_zero_llm_and_produces_valid_decision():
    ctx = _ctx()
    d = await RuleDecider().decide(ctx)
    assert d["source"] == "rule" and d["model"] == {"loader": "DiffusersLoader", "model_path": "anything-v5"}
    assert d["sampler"] == "dpmpp_2m" and d["scheduler"] == "karras"
    assert d["width"] % 8 == 0 and d["height"] % 8 == 0
    assert "anime" not in d["positive_prefix"] and d["positive_prefix"]  # 来自清单的质量前缀
    oi = load_object_info()
    oi["DiffusersLoader"]["input"]["required"]["model_path"][0] = ["anything-v5"]
    from app.comfy.templates import render
    wf = render(build_txt2img(d), prompt="1girl", negative="x", seed=1, width=d["width"], height=d["height"])
    assert validate_workflow(wf, oi) == []


async def test_rule_decider_without_local_model_raises():
    with pytest.raises(ValueError, match="先在工坊下载"):
        await RuleDecider().decide(_ctx(local=[]))


async def test_decider_finalizer_rejects_offline_choices():
    ctx = _ctx(local=[{"id": "x", "model_path": "x", "loader": "DiffusersLoader", "folder": "diffusers"}])
    with pytest.raises(ValueError, match="不可用的采样器"):
        await LLMDecider(_StaticLLM({"model": {"loader": "DiffusersLoader", "model_path": "x"},
                                     "sampler": "dpm_3_xyz"})).decide(ctx)
    with pytest.raises(ValueError, match="本地不存在"):
        await LLMDecider(_StaticLLM({"model": {"model_path": "ghost"}, "sampler": "euler"})).decide(ctx)


class _StaticLLM:
    def __init__(self, data: dict) -> None:
        self.data = data

    async def chat_json(self, system: str, user: str, **kw) -> dict:
        assert "参数决策师" in system and "本地模型清单" in user
        return self.data


async def test_llm_decider_uses_fake_llm_and_marks_source(fake_llm):
    d = await LLMDecider(fake_llm).decide(_ctx(kind="shot"))
    assert d["source"] == "llm" and d["steps"] == 24 and d["cfg"] == 6.5
    assert fake_llm.calls[-1]["system"].startswith("你是出图工作流参数决策师")


# ---- 编排 ----
async def test_forge_run_rule_produces_sample_and_decision(fake_forge, tmp_path):
    out = await fake_forge.run("character", decider="rule", seed=42)
    assert out["decision"]["source"] == "rule" and out["seed"] == 42
    assert out["sample_file"].startswith("character-42-") and out["sample_url"].startswith("/api/comfy/forge/samples/")
    assert (tmp_path / "samples" / out["sample_file"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(fake_forge.comfy.submitted) == 1
    sent = fake_forge.comfy.submitted[0]
    assert "character sheet" in sent["4"]["inputs"]["text"] and sent["7"]["inputs"]["seed"] == 42
    assert out["workflow"]["4"]["inputs"]["text"] == "{{prompt}}"


async def test_rule_decider_prefers_sdxl_and_accepts_explicit_model():
    local = [
        {"id": "anything-v5", "model_path": "anything-v5", "loader": "DiffusersLoader",
         "folder": "diffusers", "style": "anime", "arch": "sd15"},
        {"id": "animagine-xl-4.0", "model_path": "animagine-xl-4.0.safetensors",
         "loader": "CheckpointLoaderSimple", "folder": "checkpoints", "style": "anime", "arch": "sdxl"},
    ]
    d = await RuleDecider().decide(_ctx(local=local))
    assert d["model"]["model_path"] == "animagine-xl-4.0.safetensors"  # SDXL 优先
    assert d["arch"] == "sdxl" and (d["width"], d["height"]) == (832, 1216)
    assert d["upscale_by"] == 1.2  # SDXL 在 6G 上放大倍数收敛

    d2 = await RuleDecider("anything-v5").decide(_ctx(local=local))
    assert d2["model"]["model_path"] == "anything-v5" and (d2["width"], d2["height"]) == (512, 768)
    assert d2["upscale_by"] == 1.5

    with pytest.raises(ValueError, match="不在本地清单"):
        await RuleDecider("ghost").decide(_ctx(local=local))


async def test_forge_run_hires_mode_submits_two_stage(fake_forge):
    out = await fake_forge.run("shot", mode="hires", seed=3)
    assert out["mode"] == "hires" and out["sample_file"].startswith("shot-hires-3-")
    sent = fake_forge.comfy.submitted[-1]
    assert sent["8"]["class_type"] == "LatentUpscaleBy" and sent["11"]["class_type"] == "PreviewImage"
    with pytest.raises(ValueError, match="mode 只能是"):
        await fake_forge.run("shot", mode="poster")


async def test_forge_run_hires_rejects_unknown_override(fake_forge):
    with pytest.raises(ValueError, match="只允许"):
        await fake_forge.run("shot", mode="hires", overrides={"upscale": 2})
    out = await fake_forge.run("shot", mode="hires", overrides={"upscale_by": 2.0, "hires_denoise": 0.35})
    assert out["decision"]["upscale_by"] == 2.0 and out["decision"]["hires_denoise"] == 0.35



async def test_forge_run_llm_decider_through_fake_llm(fake_forge, fake_llm):
    out = await fake_forge.run("shot", decider="llm")
    assert out["decision"]["source"] == "llm" and len(fake_llm.calls) == 1


async def test_forge_run_overrides_adjust_resolution_and_reject_unknown(fake_forge):
    out = await fake_forge.run("character", seed=1, overrides={"width": 768, "height": 512, "steps": 20})
    assert (out["decision"]["width"], out["decision"]["height"], out["decision"]["steps"]) == (768, 512, 20)
    assert fake_forge.comfy.submitted[-1]["6"]["inputs"] == {"width": 768, "height": 512, "batch_size": 1}
    assert out["workflow"]["6"]["inputs"]["width"] == "{{width}}"  # 模板仍是占位符，数值在 decision 里
    with pytest.raises(ValueError, match="只允许"):
        await fake_forge.run("character", overrides={"sampler": "euler", "hack": 1})
    with pytest.raises(ValueError, match="不可用的采样器"):
        await fake_forge.run("character", overrides={"sampler": "nope"})


async def test_forge_run_requires_local_model_and_known_kind(fake_forge):
    fake_forge.comfy.local["diffusers"] = []
    with pytest.raises(ValueError, match="本地没有 lite 档可用模型"):
        await fake_forge.run("character")
    with pytest.raises(ValueError, match="kind 只能是"):
        await fake_forge.run("poster")


async def test_forge_probe_reports_tier_local_and_catalog(fake_forge):
    p = await fake_forge.probe()
    assert p["tier"] == LITE_TIER and p["vram_total"] == 6 * 1024**3
    assert [m["id"] for m in p["local_models"]] == ["anything-v5"]
    ids = {e["id"]: e for e in p["catalog"]}
    assert ids["anything-v5"]["local"] is True and ids["dreamshaper-8"]["local"] is False
    assert p["models_dir"].endswith("models")


async def test_forge_accept_saves_template_and_deletes_sample(fake_forge, tmp_path, monkeypatch):
    from app.comfy import templates as T
    monkeypatch.setattr(T, "WORKFLOWS_DIR", tmp_path / "workflows")
    out = await fake_forge.run("shot", seed=7)
    sample = tmp_path / "samples" / out["sample_file"]
    assert sample.exists()
    path = fake_forge.accept("shot", "shot", LITE_TIER, out["decision"], out["workflow"],
                             out["default_negative"], out["sample_file"])
    assert path.exists() and not sample.exists()
    tpl = T.load_template("shot")
    assert tpl.kind == "shot" and tpl.decision["source"] == "rule"


# ---- 下载 ----
def _dl(handler, **kw) -> Downloader:
    return Downloader(hf_endpoint="https://hf-mirror.test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kw)


async def test_downloader_lists_filters_and_downloads_repo(tmp_path):
    sizes = {"model_index.json": 5, "unet/model.safetensors": 1000, "safety_checker/model.safetensors": 999}
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if "/api/models/" in request.url.path:
            return httpx.Response(200, json={"siblings": [{"rfilename": k, "size": v} for k, v in sizes.items()]})
        assert request.headers.get("range") is None
        name = request.url.path.split("/resolve/main/")[1]
        body = b"x" * sizes[name]
        return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

    dl = _dl(handler)
    files = await dl.download_repo("org/repo", tmp_path / "m", ignore_prefixes=("safety_checker/",), on_progress=None)
    assert [f.name for f in files] == ["model_index.json", "model.safetensors"]
    assert not (tmp_path / "m" / "safety_checker").exists()
    assert len(seen) == 3 and not list(tmp_path.rglob("*.part"))
    await dl.aclose()


async def test_downloader_resumes_from_part_file(tmp_path):
    dest = tmp_path / "big.bin"
    dest.with_name("big.bin.part").write_bytes(b"a" * 400)
    ranges = []

    def handler(request: httpx.Request) -> httpx.Response:
        ranges.append(request.headers.get("range"))
        return httpx.Response(206, content=b"b" * 600, headers={"content-length": "600"})

    dl = _dl(handler)
    await dl.fetch("https://hf-mirror.test/x/big.bin", dest, expected_size=1000)
    assert ranges == ["bytes=400-"] and dest.read_bytes() == b"a" * 400 + b"b" * 600
    await dl.aclose()


async def test_downloader_size_mismatch_and_404(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if "/api/models/" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, content=b"short", headers={"content-length": "5"})

    dl = _dl(handler)
    with pytest.raises(DownloadError, match="下载不完整"):
        await dl.fetch("https://hf-mirror.test/f.bin", tmp_path / "f.bin", expected_size=999)
    assert (tmp_path / "f.bin.part").exists()  # 半成品保留，重试续传
    with pytest.raises(DownloadError):
        await dl.hf_files("gated/repo")  # 404 由下一个 handler 覆盖
    await dl.aclose()


async def test_downloader_hf_404_and_civitai_needs_token(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if "civitai" in request.url.host:
            return httpx.Response(403 if "Authorization" not in request.headers else 200,
                                  content=b"ok", headers={"content-length": "2"})
        return httpx.Response(404)

    dl = _dl(handler, civitai_token="")
    with pytest.raises(DownloadError, match="gated"):
        await dl.hf_files("gated/repo")
    with pytest.raises(NeedsToken):
        await dl.download_civitai("57818", tmp_path / "m.safetensors")
    dl2 = _dl(handler, civitai_token="tok")
    out = await dl2.download_civitai("57818", tmp_path / "m.safetensors")
    assert out.read_bytes() == b"ok"
    await dl.aclose(); await dl2.aclose()


async def test_forge_download_single_file_entry(tmp_path):
    """P4.9：single_files 条目只下清单里的文件（不拉整个仓库），并核验 ComfyUI 已识别。"""
    from app.forge.forge import Forge
    from tests.fakes import FakeComfy

    body = b"x" * 128

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/resolve/main/animagine-xl-4.0.safetensors")
        return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

    dl = Downloader(hf_endpoint="https://hf.test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    comfy = FakeComfy(local={"checkpoints": ["animagine-xl-4.0.safetensors"], "diffusers": [], "loras": [], "vae": []})
    forge = Forge(comfy, None, models_dir=tmp_path / "models", downloader=dl)
    job = forge.start_download("animagine-xl-4.0")
    await job.task
    assert job.status == "done", job.error
    dest = tmp_path / "models" / "checkpoints" / "animagine-xl-4.0.safetensors"
    assert dest.read_bytes() == body
    assert job.result["visible_to_comfy"] is True
    await dl.aclose()


async def test_forge_download_job_requires_models_dir_and_reports_errors(fake_forge, tmp_path):
    fake_forge.models_dir = None
    with pytest.raises(ValueError, match="COMFYUI_MODELS_DIR"):
        fake_forge.start_download("anything-v5")
    fake_forge.models_dir = tmp_path / "models"
    with pytest.raises(KeyError):
        fake_forge.start_download("ghost")
    with pytest.raises(PermissionError, match="CIVITAI_TOKEN"):
        fake_forge.start_download("sdxl-base-1.0")
