"""端点行为测试：建项目 / 列表 / 404。"""
from httpx import AsyncClient


async def test_create_project_returns_201_with_fields(client: AsyncClient):
    resp = await client.post(
        "/api/projects",
        json={"name": "合租故事", "idea": "毕业男生去远方城市工作找房……", "style_config": {"style_suffix": "日系漫剧"}},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["id"] > 0
    assert data["name"] == "合租故事"
    assert data["status"] == "draft"
    # 灵感一字不改保留
    assert data["idea"] == "毕业男生去远方城市工作找房……"


async def test_create_project_requires_name_and_idea(client: AsyncClient):
    assert (await client.post("/api/projects", json={"idea": "只有灵感"})).status_code == 422
    assert (await client.post("/api/projects", json={"name": "只有名字"})).status_code == 422


async def test_list_projects(client: AsyncClient, make_project):
    await make_project("A")
    await make_project("B")
    resp = await client.get("/api/projects")
    assert resp.status_code == 200
    names = [p["name"] for p in resp.json()]
    assert names == ["B", "A"]  # 按 id 倒序


async def test_expand_404_for_unknown_project(client: AsyncClient):
    assert (await client.post("/api/projects/999/expand")).status_code == 404
    assert (await client.post("/api/projects/999/split")).status_code == 404
    assert (await client.get("/api/projects/999/storyboard")).status_code == 404
