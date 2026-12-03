"""P4 批量出图测试：202 job、串行进度、blocked/errors/skipped 语义、409/404/422。全程零成本。"""
import asyncio
import time

import pytest
from httpx import AsyncClient

from app.services import batch_service
from tests.test_generate import _project_with_split, _parse_sse, _prompt_char


async def _wait_job(client: AsyncClient, project_id: int, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        r = await client.get(f"/api/projects/{project_id}/batch_jobs/{job_id}")
        assert r.status_code == 200
        last = r.json()
        if last["status"] in ("done", "error"):
            return last
        await asyncio.sleep(0.02)
    raise AssertionError(f"batch job not finished in {timeout}s: {last}")


async def _prepared(client, fake_comfy, seeded_templates):
    """expand+split+extract+prompt+模板就绪；返回 (project, shots, chars)。"""
    p, first_shot, chars = await _project_with_split(client)
    await _prompt_char(client, chars[0]["id"])
    seeded_templates()
    # 三个镜头 id（FakeLLM 固定数据 2 场景 3 镜）
    split = _parse_sse((await client.post(f"/api/projects/{p['id']}/split", json={})).text)[-1][1]
    shots = [s for sc in split["scenes"] for s in sc["shots"]]
    return p, shots, chars


@pytest.mark.asyncio
async def test_batch_422_scene_without_scene_id(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "scene"})
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_batch_404_unknown_project(client):
    r = await client.post("/api/projects/9999/generate_batch", json={"scope": "project"})
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_batch_404_scene_not_in_project(client, make_project):
    p1 = await make_project()
    p2 = await make_project(name="另一个", idea="别的灵感")
    r = await client.post(
        f"/api/projects/{p1['id']}/generate_batch", json={"scope": "scene", "scene_id": 9999}
    )
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_batch_empty_project_done_with_zero_total(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "project"})
    assert r.status_code == 202
    job_id = r.json()["id"]
    job = await _wait_job(client, p["id"], job_id)
    assert job["status"] == "done"
    assert job["progress"]["total"] == 0


@pytest.mark.asyncio
async def test_batch_project_generates_all_shots(client, fake_comfy, seeded_templates):
    p, shots, chars = await _prepared(client, fake_comfy, seeded_templates)
    r = await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "project"})
    assert r.status_code == 202
    assert r.json()["status"] == "pending"
    job = await _wait_job(client, p["id"], r.json()["id"])

    assert job["status"] == "done"
    assert job["progress"]["total"] == 3
    assert job["progress"]["generated"] == 3
    assert job["progress"]["skipped"] == 0
    assert job["errors"] == [] and job["blocked"] == []

    # 库里三镜全部 generated，assets 各一条
    sb = (await client.get(f"/api/projects/{p['id']}/storyboard")).json()
    for sc in sb["scenes"]:
        for s in sc["shots"]:
            assert s["status"] == "generated" and s["prompt"]
    assets = (await client.get(f"/api/projects/{p['id']}/assets")).json()["assets"]
    assert len([a for a in assets if a["kind"] == "shot"]) == 3


@pytest.mark.asyncio
async def test_batch_skips_generated_and_blocklist(client, fake_comfy, seeded_templates, db_session_factory):
    """默认跳过已出图镜头；无英文 tag 计 blocked 不调 Comfy。"""
    p, shots, chars = await _prepared(client, fake_comfy, seeded_templates)

    # 把第三个镜头的英文 tag 清空 → blocked
    async with db_session_factory() as db:
        from app.models.tables import Shot
        shot = await db.get(Shot, shots[2]["id"])
        shot.image_prompt_en = ""
        await db.commit()

    r = await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "project"})
    job = await _wait_job(client, p["id"], r.json()["id"])
    assert job["status"] == "done"
    assert job["progress"]["generated"] == 2
    assert job["blocked"] == ["S02_01"]


@pytest.mark.asyncio
async def test_batch_error_keeps_going(client, fake_comfy, seeded_templates):
    """单张执行失败记 errors 继续：fail_job 全挂 → 3 条 errors，job 仍 done。"""
    p, shots, chars = await _prepared(client, fake_comfy, seeded_templates)
    fake_comfy.fail_job = True

    r = await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "project"})
    job = await _wait_job(client, p["id"], r.json()["id"])
    assert job["status"] == "done"
    assert len(job["errors"]) == 3
    assert all("CUDA out of memory" in e["error"] for e in job["errors"])
    assert job["progress"]["generated"] == 0
    fake_comfy.fail_job = False


@pytest.mark.asyncio
async def test_batch_409_when_already_running(client, fake_comfy, seeded_templates):
    p, shots, chars = await _prepared(client, fake_comfy, seeded_templates)
    # 直接塞一个 running 态 job 模拟并发
    batch_service.JOBS["fake-running"] = {
        "id": "fake-running", "kind": "generate_batch",
        "project_id": p["id"], "status": "running",
    }
    try:
        r = await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "project"})
        assert r.status_code == 409
    finally:
        batch_service.JOBS.pop("fake-running", None)


@pytest.mark.asyncio
async def test_batch_job_404(client, make_project):
    p = await make_project()
    r = await client.get(f"/api/projects/{p['id']}/batch_jobs/nonexistent")
    assert r.status_code == 404
