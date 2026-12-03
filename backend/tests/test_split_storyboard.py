"""拆分与分镜表测试：split SSE 契约（progress→done）、落库、storyboard 结构、未扩写 409。"""
import json

from httpx import AsyncClient


def _parse_sse(text: str) -> list[tuple[str, str]]:
    events = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        event = data_raw = ""
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data_raw += line[6:]
        if data_raw:
            data_raw = json.loads(data_raw)
        events.append((event, data_raw))
    return events


async def _split(client: AsyncClient, project_id: int) -> dict:
    """跑 split SSE 流，返回 done.data（= 旧同步契约 {scenes:[...]}）。"""
    resp = await client.post(f"/api/projects/{project_id}/split")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    kinds = [e for e, _ in events]
    assert kinds[-1] == "done"
    assert "token" not in kinds  # split 不逐 token 流
    return events[-1][1]


async def test_split_without_script_returns_409(client: AsyncClient, make_project):
    project = await make_project()
    resp = await client.post(f"/api/projects/{project['id']}/split")
    assert resp.status_code == 409
    assert "expand" in resp.json()["detail"]


async def test_split_sse_event_sequence_and_payload(client: AsyncClient, make_project):
    """progress(requesting→saving) → done；done.data 与旧同步契约同构。"""
    project = await make_project()
    await client.post(f"/api/projects/{project['id']}/expand")
    resp = await client.post(f"/api/projects/{project['id']}/split")
    events = _parse_sse(resp.text)
    kinds = [e for e, _ in events]
    assert kinds == ["progress", "progress", "done"]
    assert events[0][1]["phase"] == "requesting"
    assert events[1][1]["phase"] == "saving" and events[1][1]["scene_count"] == 2

    scenes = events[-1][1]["scenes"]
    assert len(scenes) == 2
    s1 = scenes[0]
    assert s1["seq"] == 1 and s1["title"] == "初到陌生城"
    assert len(s1["shots"]) == 2
    shot = s1["shots"][0]
    assert shot["status"] == "pending"
    assert shot["emotion"] == "忐忑"
    assert shot["image_desc"]
    # P2 执行字段落库
    assert shot["shot_size"] == "全景"
    assert shot["camera_move"] == "摇"
    assert shot["duration_sec"] == 4
    assert shot["transition"] == "硬切"
    assert shot["sfx"] == "车站广播"
    # 场景资产提示词落库
    assert s1["visual_prompt"] == "车站外广场，阴天，自然光，低饱和冷色调，行李箱"


async def test_split_twice_replaces_old_data(client: AsyncClient, make_project):
    """覆盖式拆分：split 两次不产生重复场景。"""
    project = await make_project()
    await client.post(f"/api/projects/{project['id']}/expand")
    await _split(client, project["id"])
    await _split(client, project["id"])

    sb = (await client.get(f"/api/projects/{project['id']}/storyboard")).json()
    assert sb["scene_count"] == 2
    assert sb["shot_count"] == 3


async def test_script_endpoint(client: AsyncClient, make_project):
    """P4.1：最新剧本全文端点（纯读零 LLM）。未扩写 null；扩写后 version=1；404。"""
    project = await make_project()
    r0 = await client.get(f"/api/projects/{project['id']}/script")
    assert r0.status_code == 200
    assert r0.json() == {"version": None, "content": None, "created_at": None}

    await client.post(f"/api/projects/{project['id']}/expand")
    r1 = await client.get(f"/api/projects/{project['id']}/script")
    assert r1.status_code == 200
    body = r1.json()
    assert body["version"] == 1
    assert body["content"].startswith("# 剧本：合租")
    assert body["created_at"]

    assert (await client.get("/api/projects/9999/script")).status_code == 404


async def test_script_versions_and_pinned_fetch(client: AsyncClient, make_project):
    """P4.2：版本列表（倒序，不含全文）+ 指定版本全文（对比视图数据源）。"""
    project = await make_project()
    await client.post(f"/api/projects/{project['id']}/expand")
    await client.post(f"/api/projects/{project['id']}/expand")

    r = await client.get(f"/api/projects/{project['id']}/scripts")
    assert r.status_code == 200
    versions = r.json()["versions"]
    assert [v["version"] for v in versions] == [2, 1]
    assert all(v["length"] > 0 and v["created_at"] for v in versions)
    assert "content" not in versions[0]

    r2 = await client.get(f"/api/projects/{project['id']}/script?version=1")
    assert r2.json()["version"] == 1
    # 未知版本退化为 null 字段（不是 404，前端对比选择器直接可用）
    r3 = await client.get(f"/api/projects/{project['id']}/script?version=99")
    assert r3.json()["version"] is None


async def test_batch_job_list_endpoint(client, make_project):
    """P4.2：项目批量任务列表（刷新页面恢复轮询用）。"""
    from app.services import batch_service

    batch_service.JOBS.clear()  # JOBS 是模块级全局：其他用例残留的同 id 项目任务会影响计数
    p = await make_project()
    batch_service.JOBS["j-done"] = {
        "id": "j-done", "kind": "generate_batch", "project_id": p["id"],
        "scope": "project", "scene_id": None, "force": False,
        "status": "done", "progress": {"done": 3, "total": 3, "generated": 3, "skipped": 0, "current_label": ""},
        "errors": [], "blocked": [], "error": None, "created_at": "2026-12-02T10:00:00",
    }
    try:
        r = await client.get(f"/api/projects/{p['id']}/batch_jobs")
        assert r.status_code == 200
        jobs = r.json()
        assert len(jobs) == 1 and jobs[0]["id"] == "j-done"
        assert "_task" not in jobs[0]
        # 别的项目看不到
        p2 = await make_project(name="另一个", idea="别的")
        assert (await client.get(f"/api/projects/{p2['id']}/batch_jobs")).json() == []
    finally:
        batch_service.JOBS.clear()


async def test_storyboard_structure(client: AsyncClient, make_project):
    project = await make_project()
    # 未拆分时空表
    sb = (await client.get(f"/api/projects/{project['id']}/storyboard")).json()
    assert sb["scene_count"] == 0 and sb["scenes"] == []

    await client.post(f"/api/projects/{project['id']}/expand")
    await _split(client, project["id"])
    sb = (await client.get(f"/api/projects/{project['id']}/storyboard")).json()

    assert sb["project_id"] == project["id"]
    assert sb["status"] == "storyboarding"
    assert sb["scene_count"] == 2 and sb["shot_count"] == 3
    seqs = [s["seq"] for s in sb["scenes"]]
    assert seqs == [1, 2]
    for scene in sb["scenes"]:
        for shot in scene["shots"]:
            assert set(shot) == {
                "id", "seq", "image_desc", "dialogue", "emotion",
                "shot_size", "camera_move", "duration_sec", "transition", "sfx",
                "image_prompt_en", "prompt", "status",
                "asset_id", "asset_url",  # P4.8：每镜最新出图回填，前端卡片缩略图用
            }
            assert shot["image_prompt_en"]  # P3：split 顺带产出英文 tag
