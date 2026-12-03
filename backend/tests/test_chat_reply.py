"""P4.7 对话问答：按需工具检索项目数据 + 规则兜底；流式回答、落库、不改剧本。"""
from app.services.intent import classify
from tests.test_expand_sse import _parse_sse


def _raw_messages(fake_llm) -> list[dict]:
    return fake_llm.raw_calls[-1]["messages"]


def _base_user(fake_llm) -> str:
    # messages = [shared_prefix, SYSTEM_CHAT, AGENT_SYSTEM, user, ...tools]
    return _raw_messages(fake_llm)[3]["content"]


async def test_chat_simple_question_uses_script_context_and_persists(
    client, make_project, fake_llm
):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")

    r = await client.post(
        f"/api/projects/{p['id']}/chat", json={"text": "这个平台是黄色软件吗？"}
    )
    events = _parse_sse(r.text)
    assert events[-1][0] == "done"
    answer = "".join(d for e, d in events if e == "token")
    assert "陪伴服务" in answer

    msgs = _raw_messages(fake_llm)
    assert "【项目剧本全文】" in msgs[0]["content"] and "# 剧本：合租" in msgs[0]["content"]
    assert "对话助手" in msgs[1]["content"]
    user = msgs[3]["content"]
    assert "这个平台是黄色软件吗？" in user
    assert "已产出剧本 v1" in user  # 历史里的长剧本只留版本提示
    assert len(msgs) == 4  # 简单问题不调工具：3 条 system/共享 + user

    done = events[-1][1]
    # 规划器 300 + 最终回答 4200
    assert done["usage"]["prompt_tokens"] == 4500
    assert done["usage"]["cache_hit_tokens"] == 3800
    assert done["tools"] == []

    versions = (await client.get(f"/api/projects/{p['id']}/scripts")).json()["versions"]
    assert len(versions) == 1  # 对话不产生新剧本版本

    rows = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    assert rows[-2]["role"] == "user" and rows[-2]["text"] == "这个平台是黄色软件吗？"
    assert rows[-1]["role"] == "assistant" and "陪伴服务" in rows[-1]["text"]
    assert rows[-1]["meta"]["mode"] == "chat"
    assert rows[-1]["meta"]["usage"]["prompt_tokens"] == 4500


async def test_chat_uses_tool_for_character_question(client, make_project, fake_llm):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    chars = (
        await client.post(f"/api/projects/{p['id']}/characters/extract")
    ).json()["characters"]

    r = await client.post(
        f"/api/projects/{p['id']}/chat", json={"text": "林远的外貌是什么？"}
    )
    assert _parse_sse(r.text)[-1][0] == "done"

    assert fake_llm.tool_plans  # 先过规划器
    plans = fake_llm.tool_plans[0]  # 首轮：带角色名清单
    assert any(t["function"]["name"] == "get_character" for t in plans["tools"])
    assert "项目角色：" in plans["messages"][-1]["content"]  # 名字清单帮规划器定位

    msgs = _raw_messages(fake_llm)
    # shared_prefix + SYSTEM_CHAT + AGENT_SYSTEM + user + assistant(tool_calls) + tool + 收尾提醒(P5.6)
    assert len(msgs) == 7
    assert msgs[6]["role"] == "user" and "不要再调用工具" in msgs[6]["content"]
    assert msgs[4]["tool_calls"][0]["function"]["name"] == "get_character"
    assert "22岁男性" in msgs[5]["content"]  # 工具真的读到了角色锚点
    assert "【项目角色卡（已定稿" not in msgs[3]["content"]  # 不再全量注入

    done = _parse_sse(r.text)[-1][1]
    assert done["tools"] == ["get_character"]


async def test_chat_falls_back_when_tools_unsupported(
    client, make_project, fake_llm, monkeypatch
):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    await client.post(f"/api/projects/{p['id']}/characters/extract")

    async def unsupported(messages, tools):
        raise RuntimeError("tools not supported")

    monkeypatch.setattr(fake_llm, "chat_tools", unsupported)
    r = await client.post(
        f"/api/projects/{p['id']}/chat", json={"text": "林远的外貌是什么？"}
    )
    assert _parse_sse(r.text)[-1][0] == "done"

    user = _base_user(fake_llm)
    assert "【项目角色卡（按需检索）】" in user
    assert "22岁男性" in user  # 规则兜底把命中的角色卡拼进来
    assert len(_raw_messages(fake_llm)) == 4  # 没有 tool 消息


async def test_chat_includes_recent_history(client, make_project, fake_llm):
    p = await make_project()
    await client.post(
        f"/api/projects/{p['id']}/chat_messages",
        json={"role": "user", "text": "主角叫什么名字？"},
    )
    await client.post(
        f"/api/projects/{p['id']}/chat_messages",
        json={"role": "assistant", "text": "叫林川。"},
    )

    await client.post(f"/api/projects/{p['id']}/chat", json={"text": "他多大？"})
    user = _base_user(fake_llm)
    assert "主角叫什么名字？" in user and "叫林川。" in user
    assert "【当前问题】\n他多大？" in user


async def test_chat_simple_greeting_skips_planner(client, make_project, fake_llm):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/chat", json={"text": "你好"})
    assert fake_llm.tool_plans == []  # 问候不花规划器调用
    assert fake_llm.raw_calls
    rows = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    assert rows[-1]["role"] == "assistant" and rows[-1]["kind"] == "done"


async def test_chat_validation(client):
    assert (await client.post("/api/projects/9999/chat", json={"text": "hi"})).status_code == 404
    created = await client.post("/api/projects", json={"name": "空问题", "idea": "灵感"})
    pid = created.json()["id"]
    assert (await client.post(f"/api/projects/{pid}/chat", json={"text": " "})).status_code == 422


async def test_chat_llm_failure_logs_error(client, make_project, fake_llm, monkeypatch):
    p = await make_project()

    async def boom(messages, **kwargs):
        if False:  # 让函数成为异步生成器；与 docs/06「假异步生成器」坑一致
            yield ""
        raise RuntimeError("boom")

    monkeypatch.setattr(fake_llm, "chat_stream_raw", boom)
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "在吗"})
    events = _parse_sse(r.text)
    assert events[-1][0] == "error" and "boom" in events[-1][1]["detail"]

    rows = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    assert rows[-2]["role"] == "user"
    assert rows[-1]["role"] == "assistant" and rows[-1]["kind"] == "error"
    assert "回答失败" in rows[-1]["text"]


def test_intent_questions_go_chat():
    assert classify("这个结局是不是太仓促了？", has_script=True)["intent"] == "chat"
    assert classify("我想问这个平台是做什么的？", has_script=True)["intent"] == "chat"
    assert classify("这个平台的设定合理吗？", has_script=True)["intent"] == "chat"
    # 出图/做角色图类指令 → 对话，不再误判「新写 / 修订」
    assert classify("角色提取过了，我们直接开始做角色图", has_script=True)["intent"] == "chat"
    assert classify("帮我生成苏晚的角色图", has_script=True)["intent"] == "chat"
    # 带命令式改写仍走修订（并先确认）
    r = classify("帮我把结局改成开放式", has_script=True)
    assert r["intent"] == "revise" and r["needs_confirm"] is True
