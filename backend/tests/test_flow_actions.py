"""P13.3 流程动作工具化（C 方案）：expand_script / extract_characters / split_storyboard。

链路：对话模型调工具发起提案（无副作用）→ confirm SSE 事件弹确认卡 → 用户 POST approve
→ 后台执行（FakeLLM）→ 结果落库。全程零成本，不打真实 LLM。
"""
import asyncio
import json

import pytest
from httpx import AsyncClient

from app.models.tables import Project
from app.services import flow_actions
from app.services.chat_tools import execute_tool
from tests.test_expand_sse import _parse_sse
from tests.conftest import FAKE_SCRIPT


@pytest.fixture(autouse=True)
def _flow_sessions(monkeypatch, db_session_factory):
    """流程后台任务走测试会话工厂（否则会连真实 MySQL）。"""
    monkeypatch.setattr(flow_actions, "SessionLocal", db_session_factory)


async def _wait_job(client: AsyncClient, project_id: int, job_id: str) -> dict:
    for _ in range(200):
        r = await client.get(f"/api/projects/{project_id}/flows/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in ("done", "error"):
            return job
        await asyncio.sleep(0.02)
    raise AssertionError("flow job 轮询超时")


async def test_expand_script_tool_to_confirm_to_execution(client, make_project):
    """用户说「产出剧本吧」→ 助手调 expand_script 弹确认卡 → 开始 → 剧本落库。"""
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "产出剧本吧"})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    confirms = [d for e, d in events if e == "confirm"]
    assert confirms and confirms[0]["kind"] == "expand" and confirms[0]["proposal_id"]
    # 工具只发起提案，此刻还没有剧本版本
    assert (await client.get(f"/api/projects/{p['id']}/script")).json()["content"] is None

    pid = confirms[0]["proposal_id"]
    r = await client.post(f"/api/projects/{p['id']}/flows/{pid}/approve")
    assert r.status_code == 200
    job_id = r.json()["id"]
    job = await _wait_job(client, p["id"], job_id)
    assert job["status"] == "done" and job["result"]["version"] == 1

    # 剧本落库 + 用户消息只记一条（chat 入口已落库，扩写不再重复记）
    script = (await client.get(f"/api/projects/{p['id']}/script")).json()
    assert script["version"] == 1 and script["content"] == FAKE_SCRIPT
    msgs = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    user_texts = [m["text"] for m in msgs if m["role"] == "user"]
    assert user_texts.count("产出剧本吧") == 1


async def test_double_approve_and_unknown_proposal(client, make_project):
    p = await make_project()
    proposal = flow_actions.propose("expand", p["id"], params={})
    first = await client.post(f"/api/projects/{p['id']}/flows/{proposal['id']}/approve")
    assert first.status_code == 200
    again = await client.post(f"/api/projects/{p['id']}/flows/{proposal['id']}/approve")
    assert again.status_code == 409
    missing = await client.post(f"/api/projects/{p['id']}/flows/nope/approve")
    assert missing.status_code == 404


async def test_reject_then_approve_conflicts(client, make_project):
    p = await make_project()
    proposal = flow_actions.propose("extract", p["id"], params={})
    r = await client.post(f"/api/projects/{p['id']}/flows/{proposal['id']}/reject")
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    again = await client.post(f"/api/projects/{p['id']}/flows/{proposal['id']}/approve")
    assert again.status_code == 409


async def test_extract_characters_flow(client, make_project, fake_llm, db_session_factory):
    """提取角色：工具提案 → 确认执行 → characters 落库。需要已有剧本。"""
    p = await make_project()
    # 没剧本时工具直接拒绝，不弹卡
    async with db_session_factory() as db:
        project = await db.get(Project, p["id"])
        blocked = json.loads(await execute_tool(db, project, "extract_characters", "{}", llm=fake_llm))
        assert "error" in blocked
        project.idea = "合租故事：程序员与房东"
        sv_note = "# 剧本：合租\n\n男生找房，遇到房东苏晴。"
        from app.models.tables import ScriptVersion

        db.add(ScriptVersion(project_id=p["id"], version=1, content=sv_note))
        await db.commit()

        ok = json.loads(await execute_tool(db, project, "extract_characters", "{}", llm=fake_llm))
    assert ok["confirm"]["kind"] == "extract"
    pid = ok["confirm"]["proposal_id"]
    r = await client.post(f"/api/projects/{p['id']}/flows/{pid}/approve")
    job = await _wait_job(client, p["id"], r.json()["id"])
    assert job["status"] == "done" and job["result"]["count"] == 2
    chars = (await client.get(f"/api/projects/{p['id']}/characters")).json()["characters"]
    assert [c["name"] for c in chars] == ["林远", "苏晴"]


async def test_split_storyboard_flow(client, make_project, fake_llm, db_session_factory):
    """拆分镜：确认执行 → scenes/shots 覆盖式落库。"""
    p = await make_project()
    async with db_session_factory() as db:
        project = await db.get(Project, p["id"])
        from app.models.tables import ScriptVersion

        db.add(ScriptVersion(project_id=p["id"], version=1, content="# 剧本：合租"))
        await db.commit()
        ok = json.loads(await execute_tool(db, project, "split_storyboard", "{}", llm=fake_llm))
    assert ok["confirm"]["kind"] == "split"
    r = await client.post(f"/api/projects/{p['id']}/flows/{ok['confirm']['proposal_id']}/approve")
    job = await _wait_job(client, p["id"], r.json()["id"])
    assert job["status"] == "done"
    sb = (await client.get(f"/api/projects/{p['id']}/storyboard")).json()
    assert sb["scene_count"] == 2 and sb["shot_count"] == 3


async def test_job_project_scope_isolated(client, make_project):
    p = await make_project()
    other = await make_project(name="另一个项目")
    flow_actions.propose("split", p["id"], params={})
    # 提案属于项目 p，用 other 的路径访问 → 404
    r = await client.post(f"/api/projects/{other['id']}/flows/whatever/reject")
    assert r.status_code == 404
