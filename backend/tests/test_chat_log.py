"""P4.3 对话消息持久化：各流程落库顺序 / 回放端点 / 补录端点 / 失败兜底。全程零成本。"""
import asyncio

from httpx import AsyncClient
from sqlalchemy import select

from app.models.tables import ChatMessage
from app.services.llm_client import get_llm
from app.main import app
from tests.conftest import FAKE_SCRIPT, FakeLLM
from tests.test_expand_sse import _parse_sse
from tests.test_generate import _project_with_split


async def _messages(client: AsyncClient, pid: int) -> list[dict]:
    r = await client.get(f"/api/projects/{pid}/chat_messages")
    assert r.status_code == 200
    return r.json()["messages"]


async def _expand_split_extract(client: AsyncClient, pid: int) -> list[dict]:
    await client.post(f"/api/projects/{pid}/expand")
    await client.post(f"/api/projects/{pid}/split", json={})
    return (await client.post(f"/api/projects/{pid}/characters/extract")).json()["characters"]


# ---- expand ----
async def test_expand_logs_user_text_then_script(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/expand", json={"idea": "两个陌生人在远城合租"})
    assert r.status_code == 200
    done = _parse_sse(r.text)[-1][1]

    msgs = await _messages(client, p["id"])
    assert [(m["role"], m["kind"]) for m in msgs] == [("user", ""), ("assistant", "done")]
    assert msgs[0]["text"] == "两个陌生人在远城合租"
    assert msgs[1]["text"] == FAKE_SCRIPT  # 剧本全文即气泡正文
    assert msgs[1]["meta"]["version"] == done["version"] == 1
    assert msgs[1]["meta"]["length"] == len(FAKE_SCRIPT)
    assert msgs[1]["meta"]["usage"]["prompt_tokens"] == 4200
    assert msgs[0]["id"] < msgs[1]["id"]
    assert msgs[0]["created_at"] and msgs[1]["created_at"]


async def test_expand_without_body_logs_script_only(client, make_project):
    """body 省略（脚本/旧前端）→ 没有用户消息，剧本仍落日志；扩写输入不变。"""
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    msgs = await _messages(client, p["id"])
    assert [(m["role"], m["text"][:6]) for m in msgs] == [("assistant", FAKE_SCRIPT[:6])]


async def test_expand_final_failure_emits_error_and_logs(client, make_project, fake_llm):
    p = await make_project()

    class Boom(FakeLLM):
        async def chat_stream(self, system, user, **kwargs):
            raise RuntimeError("gateway down")
            yield  # noqa: F401 - 使其成为异步生成器，异常在首次迭代时抛出

    app.dependency_overrides[get_llm] = lambda: Boom()
    try:
        r = await client.post(f"/api/projects/{p['id']}/expand", json={"idea": "灵感"})
    finally:
        app.dependency_overrides[get_llm] = lambda: fake_llm
    events = _parse_sse(r.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["detail"] == "gateway down"

    msgs = await _messages(client, p["id"])
    # 用户输入在调模型前已落库；失败再记一条错误，不再有"孤儿"输入
    assert [(m["role"], m["kind"]) for m in msgs] == [("user", ""), ("assistant", "error")]
    assert msgs[1]["text"] == "扩写失败：gateway down"


# ---- split / extract ----
async def test_split_logs_done_text_matching_event(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    done = _parse_sse((await client.post(f"/api/projects/{p['id']}/split", json={})).text)[-1][1]
    assert done["text"] == "拆分完成：2 场景 / 3 镜"

    msgs = await _messages(client, p["id"])
    split_msg = [m for m in msgs if m["role"] == "system"]
    assert len(split_msg) == 1
    assert split_msg[0]["kind"] == "done" and split_msg[0]["text"] == done["text"]


async def test_extract_logs_count(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    chars = (await client.post(f"/api/projects/{p['id']}/characters/extract")).json()["characters"]
    msgs = await _messages(client, p["id"])
    last = msgs[-1]
    assert (last["role"], last["kind"], last["text"]) == ("system", "done", "已提取 2 个角色，开始逐个澄清")
    assert last["meta"]["count"] == len(chars) == 2


# ---- clarify ----
async def test_clarify_character_logs_ask_answer_done(client, make_project):
    p, _shot, chars = await _project_with_split(client)
    cid = chars[1]["id"]
    topic = f"character:{cid}"

    r1 = _parse_sse((await client.post(f"/api/projects/{p['id']}/clarify", json={"topic": topic})).text)
    assert r1[-1][1]["label"] == chars[1]["name"]
    r2 = _parse_sse((await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": topic, "answer": "齐肩黑发"}
    )).text)
    assert r2[-1][1]["text"] == f"{chars[1]['name']} 画像已落库"

    msgs = await _messages(client, p["id"])
    tail = msgs[-3:]
    assert [(m["role"], m["kind"]) for m in tail] == [("assistant", "ask"), ("user", ""), ("assistant", "done")]
    assert tail[0]["text"] == r1[-1][1]["question"]
    assert tail[0]["meta"] == {"topic": topic, "label": chars[1]["name"]}
    assert tail[1]["text"] == "齐肩黑发"
    assert tail[2]["text"] == r2[-1][1]["text"]


async def test_clarify_script_and_shot_done_text(client, make_project):
    p, first_shot, _chars = await _project_with_split(client)
    done_script = _parse_sse((await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": "script", "answer": "轻松喜剧"}
    )).text)[-1][1]
    assert done_script["text"] == "创作要素已确认" and done_script["label"] == "创作要素"

    done_shot = _parse_sse((await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": f"shot:{first_shot['id']}", "answer": "黄昏"}
    )).text)[-1][1]
    assert done_shot["text"] == "镜头画面已更新（新英文 tag 落库）"
    assert done_shot["label"] == f"镜头 {first_shot['id']}"


async def test_clarify_invalid_topic_logs_error(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/clarify", json={"topic": "whatever"})
    assert _parse_sse(r.text)[0][0] == "error"
    msgs = await _messages(client, p["id"])
    assert msgs[-1]["kind"] == "error"
    assert msgs[-1]["text"].startswith("澄清失败：")
    assert msgs[-1]["meta"] == {"topic": "whatever"}


# ---- 批量出图 ----
async def test_batch_logs_start_then_summary_in_order(client, make_project):
    p = await make_project()  # 空项目：瞬间结束，专门验证「启动」排在「结束」之前
    job = (await client.post(f"/api/projects/{p['id']}/generate_batch", json={"scope": "project"})).json()
    for _ in range(100):
        cur = (await client.get(f"/api/projects/{p['id']}/batch_jobs/{job['id']}")).json()
        if cur["status"] in ("done", "error"):
            break
        await asyncio.sleep(0.02)
    assert cur["status"] == "done"
    assert cur["summary"] == "批量出图结束：出图 0/0"

    msgs = await _messages(client, p["id"])
    assert [m["text"] for m in msgs] == ["批量出图已启动（整项目）", "批量出图结束：出图 0/0"]
    assert msgs[-1]["meta"]["job_id"] == job["id"] and msgs[-1]["kind"] == "done"


# ---- 回放 / 补录端点 ----
async def test_chat_post_and_replay_with_after_id(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/chat_messages",
                          json={"role": "user", "text": "你好"})
    assert r.status_code == 201 and r.json()["role"] == "user" and r.json()["created_at"]
    await client.post(f"/api/projects/{p['id']}/chat_messages",
                      json={"role": "assistant", "text": "我是剧本助手", "kind": ""})
    await client.post(f"/api/projects/{p['id']}/chat_messages",
                      json={"role": "assistant", "text": "网络断了", "kind": "error"})

    msgs = await _messages(client, p["id"])
    assert [m["text"] for m in msgs] == ["你好", "我是剧本助手", "网络断了"]
    assert msgs[2]["kind"] == "error"

    inc = (await client.get(f"/api/projects/{p['id']}/chat_messages?after_id={msgs[0]['id']}")).json()
    assert [m["id"] for m in inc["messages"]] == [msgs[1]["id"], msgs[2]["id"]]


async def test_chat_post_validation(client, make_project):
    p = await make_project()
    assert (await client.post(f"/api/projects/{p['id']}/chat_messages",
                              json={"role": "bot", "text": "x"})).status_code == 422
    assert (await client.post(f"/api/projects/{p['id']}/chat_messages",
                              json={"role": "user", "text": ""})).status_code == 422
    assert (await client.post(f"/api/projects/{p['id']}/chat_messages",
                              json={"role": "user", "text": "x", "kind": "stream"})).status_code == 422
    assert (await client.get("/api/projects/9999/chat_messages")).status_code == 404


async def test_chat_messages_scoped_per_project(client, make_project, db_session_factory):
    p1 = await make_project(name="A")
    p2 = await make_project(name="B")
    await client.post(f"/api/projects/{p1['id']}/expand", json={"idea": "甲"})
    assert await _messages(client, p2["id"]) == []
    async with db_session_factory() as db:
        rows = (await db.execute(select(ChatMessage).where(ChatMessage.project_id == p2["id"]))).scalars().all()
    assert rows == []
