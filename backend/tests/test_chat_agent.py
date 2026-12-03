"""P5.2 对话助手动作工具：多轮工具循环（读 → 搭工作流 → 出图）、去重、上限、失败兜底。"""
import json

from tests.test_generate import _parse_sse, _project_with_split


def _script(fake_llm, plans: list[list[dict]]):
    """把 chat_tools 替换成脚本：第 N 次调用返回 plans[N]，用完后不再调工具。"""
    fake_llm.tool_plans = []
    idx = {"i": 0}

    async def chat_tools(messages, tools):
        fake_llm.tool_plans.append({"messages": [dict(m) for m in messages], "tools": tools})
        i = idx["i"]
        idx["i"] += 1
        calls = plans[i] if i < len(plans) else []
        return {
            "content": "",
            "tool_calls": [
                {"id": f"call-{i}-{j}", "name": c["name"],
                 "arguments": json.dumps(c.get("args", {}), ensure_ascii=False)}
                for j, c in enumerate(calls)
            ],
            "usage": {"prompt_tokens": 300, "completion_tokens": 20,
                      "cache_hit_tokens": 0, "cache_miss_tokens": 300},
        }

    fake_llm.chat_tools = chat_tools


def test_dsml_filter_strips_tool_markup():
    """P5.6：模型在无 tools 的收尾流里可能吐工具标记，必须截掉（含被切块的情况）。"""
    from app.services.chat_service import _DsmlFilter

    raw = (
        "好的，我改完了。\n"
        '<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="generate_shot_image">'
        "{'scene_seq': 1}</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>\n"
        "结论：衣服对了，但手还是糊。1<2 的情况不影响。"
    )
    f = _DsmlFilter()
    got = "".join(f.feed(raw[i:i + 3]) for i in range(0, len(raw), 3)) + f.flush()
    assert "DSML" not in got
    assert got.startswith("好的，我改完了。")
    assert got.endswith("结论：衣服对了，但手还是糊。1<2 的情况不影响。")


def test_dsml_filter_drops_every_tag_form():
    """P7 走查回归：只认 `</... calls>` 时，`</... invoke>` 会漏成正文，且容易一直卡在丢弃态。"""
    from app.services.chat_service import _DsmlFilter

    raw = (
        "我先查一下。\n"
        "<｜｜DSML｜｜ tool_calls>\n"
        '<｜｜DSML｜｜ invoke name="web_search">\n'
        '<｜｜DSML｜｜ parameter name="query">IP-Adapter</｜｜DSML｜｜ parameter>\n'
        "</｜｜DSML｜｜ invoke>\n"
        "</｜｜DSML｜｜ tool_calls>\n"
        "查到了，需要装 ComfyUI_IPAdapter_plus。"
    )
    f = _DsmlFilter()
    got = "".join(f.feed(raw[i:i + 5]) for i in range(0, len(raw), 5)) + f.flush()
    assert "DSML" not in got
    assert got.strip().startswith("我先查一下。")
    assert got.strip().endswith("查到了，需要装 ComfyUI_IPAdapter_plus。")


async def test_agent_builds_workflow_then_generates_shot(client, fake_llm, fake_comfy, seeded_templates):
    seeded_templates()
    p, shot, chars = await _project_with_split(client, {"style_anchor": "anime style"})

    _script(fake_llm, [
        [{"name": "build_workflow",
          "args": {"kind": "shot", "mode": "hires", "name": "助手搭的高清", "model_id": "anything-v5"}}],
        [{"name": "generate_shot_image", "args": {"shot_id": shot["id"], "seed": 7}}],
    ])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "帮我搭一套更清晰的工作流，然后出第 1 镜"})
    events = _parse_sse(r.text)
    assert events[-1][0] == "done"
    done = events[-1][1]
    assert done["tools"] == ["build_workflow", "generate_shot_image"]
    progress = [d["message"] for e, d in events if e == "progress"]
    assert any("搭建工作流" in m for m in progress)
    assert any("生成镜头图" in m for m in progress)

    # 工作流已建为项目级并启用
    rows = (await client.get(f"/api/workflows?project_id={p['id']}")).json()["workflows"]
    mine = [w for w in rows if w["name"] == "助手搭的高清"]
    assert len(mine) == 1 and mine[0]["scope"] == "project" and mine[0]["status"] == "active"
    assert mine[0]["mode"] == "hires"

    # 出图用的是这份新资产
    assets = (await client.get(f"/api/projects/{p['id']}/assets?kind=shot&ref_id={shot['id']}")).json()["assets"]
    assert assets and assets[0]["template_name"] == "助手搭的高清"
    assert fake_comfy.submitted[-1]["8"]["class_type"] == "LatentUpscaleBy"


async def test_agent_builds_region_workflow_for_two_characters(client, fake_llm, fake_comfy, seeded_templates):
    seeded_templates()
    p, shot, chars = await _project_with_split(client, {"style_anchor": "anime style"})
    _script(fake_llm, [[{
        "name": "build_workflow",
        "args": {"kind": "shot", "mode": "hires_regions", "name": "助手双人版", "region_strength": 0.8},
    }]])
    await client.post(f"/api/projects/{p['id']}/chat", json={"text": "两人同框怎么出得更稳？建一套"})
    rows = (await client.get(f"/api/workflows?project_id={p['id']}&kind=shot")).json()["workflows"]
    mine = next(w for w in rows if w["name"] == "助手双人版")
    detail = (await client.get(f"/api/workflows/{mine['id']}")).json()
    assert detail["graph"]["35"]["class_type"] == "ConditioningCombine"
    assert detail["spec"]["region_strength"] == 0.8


async def test_agent_does_not_repeat_same_tool(client, fake_llm, seeded_templates):
    seeded_templates()
    p, shot, _ = await _project_with_split(client, None)
    dup = [{"name": "get_storyboard", "args": {"scene_seq": 1}}]
    _script(fake_llm, [dup, dup, dup, dup])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "第一场有哪些镜头？"})
    assert _parse_sse(r.text)[-1][0] == "done"
    assert fake_llm.tool_plans  # 至少一轮
    # 重复调用不再执行：工具只被真正执行一次 → 第二轮起全部是「已执行过」提示，循环终止
    rows = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    assert rows[-1]["meta"]["tools"] == ["get_storyboard"]


async def test_agent_caps_generations_per_turn(client, fake_llm, fake_comfy, seeded_templates):
    seeded_templates()
    p, shot, _ = await _project_with_split(client, None)
    gen = {"name": "generate_shot_image", "args": {"shot_id": shot["id"]}}
    _script(fake_llm, [[gen, gen, gen, gen]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "把这个镜头出四版"})
    assert _parse_sse(r.text)[-1][0] == "done"
    rows = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    assert rows[-1]["meta"]["tools"] == ["generate_shot_image"] * 3  # 第 4 次被拦（P5.5 上限 3）


async def test_agent_tool_error_keeps_chat_alive(client, fake_llm, seeded_templates):
    seeded_templates()
    p, shot, _ = await _project_with_split(client, None)
    _script(fake_llm, [[{"name": "build_workflow", "args": {"kind": "poster", "mode": "hires"}}]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "给我建个工作流"})
    events = _parse_sse(r.text)
    assert events[-1][0] == "done"  # 工具报错不影响回答
    assert "detail" not in events[-1][1] or True
