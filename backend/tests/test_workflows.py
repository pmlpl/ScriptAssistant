"""P5.1 工作流资产：CRUD / 启用互斥 / 项目覆盖 / 文件迁移 / 出图接资产 / 重出样图。"""
import json

from app.comfy import templates as T

SPEC = {
    "model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
    "width": 512, "height": 768, "steps": 26, "cfg": 7.0,
    "sampler": "dpmpp_2m", "scheduler": "karras",
    "positive_prefix": "masterpiece, best quality", "negative": "lowres",
    "source": "rule",
}


async def _create(client, name="测试工作流", mode="hires", project_id=None, spec=None):
    return await client.post(
        "/api/workflows",
        json={
            "project_id": project_id,
            "name": name,
            "kind": "shot",
            "mode": mode,
            "spec": spec or SPEC,
        },
    )


async def test_workflow_crud_and_name_conflict(client):
    r = await _create(client)
    assert r.status_code == 201, r.text
    wf = r.json()
    assert wf["scope"] == "global" and wf["mode"] == "hires" and wf["status"] == "draft"

    lst = (await client.get("/api/workflows")).json()["workflows"]
    assert [w["name"] for w in lst] == ["测试工作流"]

    dup = await _create(client)
    assert dup.status_code == 422 and "同名" in dup.json()["detail"]

    detail = (await client.get(f"/api/workflows/{wf['id']}")).json()
    assert detail["graph"]["8"]["class_type"] == "LatentUpscaleBy"  # hires 由构建器渲染

    patched = await client.patch(f"/api/workflows/{wf['id']}", json={"name": "改名后"})
    assert patched.status_code == 200 and patched.json()["name"] == "改名后"

    # 改 spec 会重建节点图并递增版本
    patched = await client.patch(
        f"/api/workflows/{wf['id']}", json={"spec": {**SPEC, "upscale_by": 2.0}}
    )
    assert patched.json()["version"] == 2

    assert (await client.delete(f"/api/workflows/{wf['id']}")).status_code == 204
    assert (await client.get(f"/api/workflows/{wf['id']}")).status_code == 404


async def test_activate_is_exclusive_per_scope_kind_mode(client):
    a = (await _create(client, name="A")).json()
    b = (await _create(client, name="B")).json()
    await client.post(f"/api/workflows/{a['id']}/activate", json={"active": True})
    await client.post(f"/api/workflows/{b['id']}/activate", json={"active": True})
    lst = {w["name"]: w["status"] for w in (await client.get("/api/workflows")).json()["workflows"]}
    assert lst == {"A": "draft", "B": "active"}  # 同 mode 互斥

    await client.post(f"/api/workflows/{b['id']}/activate", json={"active": False})
    lst = {w["name"]: w["status"] for w in (await client.get("/api/workflows")).json()["workflows"]}
    assert lst == {"A": "draft", "B": "draft"}


async def test_project_copy_overrides_global(client, db_session_factory):
    p = (await client.post("/api/projects", json={"name": "项目A", "idea": "灵感"})).json()
    g = (await _create(client, name="全局版")).json()
    copy = await client.post(
        f"/api/workflows/{g['id']}/duplicate", json={"project_id": p["id"], "name": "项目版"}
    )
    assert copy.status_code == 201
    mine = copy.json()
    assert mine["scope"] == "project" and mine["project_id"] == p["id"]

    await client.post(f"/api/workflows/{g['id']}/activate", json={"active": True})
    await client.post(f"/api/workflows/{mine['id']}/activate", json={"active": True})
    rows = (await client.get(f"/api/workflows?project_id={p['id']}")).json()["workflows"]
    assert {w["name"]: w["status"] for w in rows} == {"全局版": "active", "项目版": "active"}

    from app.services import workflow_assets as assets

    async with db_session_factory() as db:
        picked = await assets.resolve_for_generation(db, p["id"], "shot", people=1)
    assert picked is not None and picked.name == "项目版"  # 项目覆盖全局


async def test_generate_uses_active_workflow_asset(client, fake_comfy, seeded_templates):
    from tests.test_generate import _project_with_split, _prompt_char

    seeded_templates()  # 文件模板兜底仍在
    p, shot, chars = await _project_with_split(client, {"style_anchor": "anime style"})
    await _prompt_char(client, chars[0]["id"])

    wf = (await _create(client, name="高清资产", mode="hires")).json()
    await client.post(f"/api/workflows/{wf['id']}/activate", json={"active": True})

    r = await client.post(f"/api/shots/{shot['id']}/generate", json={"seed": 1})
    assert r.status_code == 200, r.text
    assert r.json()["template_name"] == "高清资产"
    assert fake_comfy.submitted[-1]["8"]["class_type"] == "LatentUpscaleBy"


async def test_region_asset_used_for_two_character_shot(client, fake_comfy, seeded_templates):
    from tests.test_generate import _project_with_split, _prompt_char

    seeded_templates()
    p, shot, chars = await _project_with_split(client, {"style_anchor": "anime style"})
    await _prompt_char(client, chars[0]["id"])
    await _prompt_char(client, chars[1]["id"])

    wf = (await _create(client, name="双人区域", mode="hires_regions")).json()
    await client.post(f"/api/workflows/{wf['id']}/activate", json={"active": True})
    r = await client.post(
        f"/api/shots/{shot['id']}/generate",
        json={"seed": 1, "character_ids": [chars[0]["id"], chars[1]["id"]]},
    )
    assert r.status_code == 200, r.text
    assert r.json()["template_name"] == "双人区域"
    assert fake_comfy.submitted[-1]["35"]["class_type"] == "ConditioningCombine"


async def test_sample_endpoint_runs_and_records_file(client, fake_forge):
    wf = (await _create(client, name="带样图")).json()
    r = await client.post(f"/api/workflows/{wf['id']}/sample", json={"seed": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sample_file"].startswith("shot-hires-5-")
    assert body["sample_url"].startswith("/api/comfy/forge/samples/")
    assert fake_forge.comfy.submitted  # 真提交到 ComfyUI 替身


async def test_seed_from_files_is_idempotent(tmp_path, monkeypatch, db_session_factory):
    from app.services import workflow_assets as assets

    d = tmp_path / "wf_seed"
    d.mkdir()
    monkeypatch.setattr(T, "WORKFLOWS_DIR", d)
    tpl = {
        "name": "shot_hires", "kind": "shot", "hardware_tier": "lite", "created_at": "x",
        "decision": SPEC, "default_negative": "lowres",
        "workflow": {"8": {"class_type": "LatentUpscaleBy", "inputs": {}}},
    }
    (d / "shot_hires.json").write_text(json.dumps(tpl), encoding="utf-8")

    async with db_session_factory() as db:
        assert await assets.seed_from_files(db) == 1
        await db.commit()
        assert await assets.seed_from_files(db) == 0  # 幂等
        rows = await assets.list_workflows(db)
    assert rows[0].name == "shot_hires" and rows[0].mode == "hires"
