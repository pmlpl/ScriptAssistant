"""P3 工坊 HTTP 端点：probe / download(202+job) / run / accept / templates / samples / jobs。"""
import asyncio

import pytest

from app.comfy import templates as T


async def test_forge_endpoints_end_to_end(client, fake_comfy, fake_forge, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "WORKFLOWS_DIR", tmp_path / "workflows")
    # probe
    r = await client.get("/api/comfy/forge/probe")
    assert r.status_code == 200 and r.json()["tier"] == "lite"
    # templates 空列表
    assert (await client.get("/api/comfy/forge/templates")).json() == {"templates": []}
    # run：rule 决策出样图
    r = await client.post("/api/comfy/forge/run", json={"kind": "character", "seed": 3})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["sample_url"].startswith("/api/comfy/forge/samples/")
    # 看样图
    r = await client.get(out["sample_url"])
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert (await client.get("/api/comfy/forge/samples/..%2Fnope")).status_code in (404, 400)
    assert (await client.get("/api/comfy/forge/samples/ghost.png")).status_code == 404
    # run：非法 kind / decider
    assert (await client.post("/api/comfy/forge/run", json={"kind": "poster"})).status_code == 422
    assert (await client.post("/api/comfy/forge/run", json={"kind": "shot", "decider": "magic"})).status_code == 422
    # run：llm 决策但 LLM 未配置
    fake_forge.llm = None
    r = await client.post("/api/comfy/forge/run", json={"kind": "shot", "decider": "llm"})
    assert r.status_code == 409 and "LLM 未配置" in r.json()["detail"]
    # accept
    body = {"name": "character", "kind": "character", "hardware_tier": "lite", "decision": out["decision"],
            "workflow": out["workflow"], "default_negative": out["default_negative"], "sample_file": out["sample_file"]}
    r = await client.post("/api/comfy/forge/templates/accept", json=body)
    assert r.status_code == 200 and r.json()["name"] == "character"
    assert [t["name"] for t in (await client.get("/api/comfy/forge/templates")).json()["templates"]] == ["character"]
    assert not (tmp_path / "samples" / out["sample_file"]).exists()
    assert (await client.get(out["sample_url"])).status_code == 404  # 样图已清理
    # 非法模板名
    r = await client.post("/api/comfy/forge/templates/accept", json={**body, "name": "bad name!"})
    assert r.status_code == 422


async def test_forge_download_endpoint_and_job_polling(client, fake_comfy, fake_forge, tmp_path):
    # 用假下载器替代（不联网）：直接在目标目录写一个文件，模拟 diffusers 目录
    class FakeDownloader:
        civitai_token = ""

        async def download_repo(self, repo, target, ignore_prefixes=(), on_progress=None):
            target.mkdir(parents=True, exist_ok=True)
            await on_progress(0, 10, "a.bin") if on_progress else None
            f = target / "model_index.json"
            f.write_text("{}")
            await on_progress(10, 10, "model_index.json") if on_progress else None
            return [f]

        async def aclose(self):
            return None

    fake_forge.downloader = FakeDownloader()
    fake_comfy.local["diffusers"] = []  # 先让模型不在本地
    r = await client.post("/api/comfy/forge/download", json={"entry_id": "anything-v5"})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["status"] in ("pending", "running") and job["kind"] == "download"
    # 下载完成后 ComfyUI 才能识别（这里在任务结束前把目录塞进本地清单）
    fake_comfy.local["diffusers"].append("anything-v5")
    for _ in range(50):
        job = (await client.get(f"/api/comfy/forge/jobs/{job['id']}")).json()
        if job["status"] in ("done", "error"):
            break
        await asyncio.sleep(0.02)
    assert job["status"] == "done", job
    assert job["result"]["visible_to_comfy"] is True
    assert job["result"]["target"].replace("\\", "/").endswith("diffusers/anything-v5")
    # 错误分支
    assert (await client.post("/api/comfy/forge/download", json={"entry_id": "ghost"})).status_code == 404
    r = await client.post("/api/comfy/forge/download", json={"entry_id": "sdxl-base-1.0"})
    assert r.status_code == 422 and r.json()["detail"]["needs_token"] is True
    assert (await client.get("/api/comfy/forge/jobs/nope")).status_code == 404
    fake_forge.models_dir = None
    r = await client.post("/api/comfy/forge/download", json={"entry_id": "anything-v5"})
    assert r.status_code == 409 and "COMFYUI_MODELS_DIR" in r.json()["detail"]
