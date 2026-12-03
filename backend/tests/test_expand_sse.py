"""扩写 SSE 端点测试：事件序列 token* → done，剧本版本落库。"""
import json

from httpx import AsyncClient
from sqlalchemy import select

from app.models.tables import ScriptVersion


def _parse_sse(text: str) -> list[tuple[str, str]]:
    """把 SSE 文本解析为 (event, data) 列表（data 为 JSON 解码后的值）。"""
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


async def test_expand_streams_token_then_done(client: AsyncClient, make_project):
    project = await make_project()
    resp = await client.post(f"/api/projects/{project['id']}/expand")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    kinds = [e for e, _ in events]
    # progress（连接/状态）→ token* → done
    assert kinds[0] == "progress"
    assert kinds[-1] == "done"
    assert set(kinds) == {"token", "done", "progress"}
    assert kinds[1:-1].count("token") > 0

    # token 拼起来 == FakeLLM 的固定剧本
    tokens = [d for e, d in events if e == "token"]
    assert "".join(tokens).startswith("# 剧本：合租")

    # done 事件携带版本信息（P4 修复双重编码：data 解一层即是 dict）
    done = events[-1][1]
    assert isinstance(done, dict)
    assert done["script_version_id"] > 0
    assert done["version"] == 1
    assert done["length"] > 0
    # P4.2：usage 透传（上下文占用 + 缓存命中率的数据源）
    assert done["usage"]["prompt_tokens"] == 4200
    assert done["usage"]["cache_hit_tokens"] == 3800
    assert done["usage"]["cache_miss_tokens"] == 400


async def test_expand_persists_script_version(
    client: AsyncClient, make_project, db_engine
):
    project = await make_project()
    await client.post(f"/api/projects/{project['id']}/expand")
    await client.post(f"/api/projects/{project['id']}/expand")  # 扩写两次 → v1、v2

    from sqlalchemy.ext.asyncio import async_sessionmaker

    S = async_sessionmaker(db_engine, expire_on_commit=False)
    async with S() as db:
        result = await db.execute(
            select(ScriptVersion)
            .where(ScriptVersion.project_id == project["id"])
            .order_by(ScriptVersion.version)
        )
        versions = result.scalars().all()
    assert [v.version for v in versions] == [1, 2]
    assert versions[0].content == versions[1].content


async def test_expand_merges_script_clarify_answers(client, make_project, fake_llm):
    """P4：script 澄清会话 done 后，expand 的 user 应合并已确认问答。"""
    p = await make_project()
    # 首轮 → question
    r1 = await client.post(f"/api/projects/{p['id']}/clarify", json={"topic": "script"})
    ev1 = _parse_sse(r1.text)
    kinds1 = [e for e, _ in ev1]
    assert kinds1[-1] == "question"
    q = ev1[-1][1]["question"]
    # 带回答 → done
    r2 = await client.post(
        f"/api/projects/{p['id']}/clarify",
        json={"topic": "script", "answer": "轻松日常喜剧，结局团圆，2 分钟短剧"},
    )
    ev2 = _parse_sse(r2.text)
    assert ev2[-1][0] == "done"
    assert ev2[-1][1]["topic"] == "script"

    # expand：user 应带上澄清问答（FakeLLM 记录 chat_stream 入参）
    await client.post(f"/api/projects/{p['id']}/expand")
    user = fake_llm.stream_calls[-1]["user"]
    assert user.startswith(p["idea"])
    assert q in user and "轻松日常喜剧" in user
