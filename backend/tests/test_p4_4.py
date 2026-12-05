"""P4.4 / P5：意图路由、扩写引用上一版、PATCH 项目、导出包视频化三件套。全程零成本。"""
import io
import json
import zipfile

import pytest
from httpx import AsyncClient

from app.services.exporter import _speak, _ts
from app.services.intent import classify, is_cancel, is_confirm
from tests.test_expand_sse import _parse_sse
from tests.test_exporter import _project_fully_prepared


# ---- 意图路由：纯函数 ----
@pytest.mark.parametrize("text,expected", [
    ("你好，你是做什么的？", "chat"),
    ("你能生成视频吗", "chat"),
    ("分镜是什么", "chat"),
    ("今天天气不错", "chat"),
    ("谢谢", "chat"),
    ("写个剧本", "expand"),
    ("给我一个悬疑短剧", "expand"),
    ("写一个关于两个陌生人在大城市合租的故事，男生是刚毕业的程序员，女生是自由插画师", "expand"),
    # 用户实测：100 字的安装说明被 ③「带素材的长文本」当成故事梗概直接扩写了
    (
        "我要给角色加 IP-Adapter，保证同一个角色跨镜头长相一致。你先联网查清楚：ComfyUI 现在该装哪个"
        " IP-Adapter 节点包、SDXL 用的是哪个权重文件、CLIP Vision 编码器用哪个文件，各自该放哪个目录。"
        "查完把安装方案给我确认，我同意后你再执行。",
        "chat",
    ),
    # P13 走查翻车句：「产出」此前不在动词表里，被判成 chat，助手空承诺了四轮
    ("产出剧本吧", "expand"),
    # 「扩写」在 _REVISE 动词表里：已有剧本时归修订（既有设计；无剧本时归 expand）
    ("现在扩写", "revise"),
    # P13 走查翻车句：「创作角色」此前命中扩写动词 +「角色」被当泛化词，弹了扩写确认卡
    ("创作角色", "extract"),
    ("开始创作角色", "extract"),
    ("提取角色", "extract"),
    ("产出角色内容", "extract"),
    ("怎么提取角色", "chat"),
    ("什么是角色卡", "chat"),
])
def test_classify_intents(text, expected):
    assert classify(text, has_script=True)["intent"] == expected


def test_classify_extract_always_needs_confirm():
    """extract 会覆盖 characters 表，必须弹确认卡；问句（怎么/什么是）仍走 chat。"""
    r = classify("提取角色", has_script=True)
    assert r == {"intent": "extract", "needs_confirm": True, "generic": False}


def test_classify_question_about_revision_needs_confirm():
    """用户实测翻车句：带「剧本」的咨询句不能再直接扩写；有剧本 → 修订 + 先确认。"""
    r = classify("可以帮我优化剧本吗？", has_script=True)
    assert r == {"intent": "revise", "needs_confirm": True, "generic": True}
    # 没剧本时「优化」无从修订 → 当新扩写，同样先确认
    assert classify("优化剧本", has_script=False)["intent"] == "expand"
    # 说清了要改什么的长指令 → 直接执行
    r2 = classify("在上一版基础上把男主写得更社恐一点，多加点内心独白，结局改成开放式", has_script=True)
    assert r2["intent"] == "revise" and r2["needs_confirm"] is False


def test_classify_unclear_and_short_idea():
    """12-30 字无动词的短灵感 → unclear（前端弹「选一个」），不猜。"""
    r = classify("两个年轻人在大城市合租的故事", has_script=False)
    assert r["intent"] == "unclear" and r["needs_confirm"] is True


def test_confirm_and_cancel_words():
    assert all(is_confirm(w) for w in ["好", "好的", "可以", "开始", "确认", "ok", "是"])
    assert all(is_cancel(w) for w in ["不", "不用了", "算了", "取消"])
    assert not is_confirm("好 开始扩写") and not is_cancel("不行，改成悲剧")


# ---- 意图路由：端点 ----
async def test_intent_endpoint_uses_has_script(client, make_project):
    p = await make_project()
    r = (await client.post(f"/api/projects/{p['id']}/intent", json={"text": "优化剧本"})).json()
    assert r["intent"] == "expand" and r["has_script"] is False and r["needs_confirm"] is True
    await client.post(f"/api/projects/{p['id']}/expand", json={})
    r = (await client.post(f"/api/projects/{p['id']}/intent", json={"text": "优化剧本"})).json()
    assert r["intent"] == "revise" and r["has_script"] is True
    r = (await client.post(f"/api/projects/{p['id']}/intent", json={"text": "好的"})).json()
    assert r["is_confirm"] is True and r["is_cancel"] is False
    assert (await client.post("/api/projects/9999/intent", json={"text": "x"})).status_code == 404
    assert (await client.post(f"/api/projects/{p['id']}/intent", json={"text": ""})).status_code == 422


# ---- expand：对话框输入生效 + 引用上一版 ----
async def test_expand_idea_overrides_project_idea(client, make_project, fake_llm):
    p = await make_project(idea="原始灵感")
    await client.post(f"/api/projects/{p['id']}/expand", json={"idea": "全新灵感：深海邮局"})
    assert fake_llm.stream_calls[-1]["user"].startswith("全新灵感：深海邮局")
    project = next(x for x in (await client.get("/api/projects")).json() if x["id"] == p["id"])
    assert project["idea"] == "全新灵感：深海邮局"
    # 扩写落库后回到草稿态，不能停留在「扩写中」（浏览器走查实锤）
    assert project["status"] == "draft"
    assert "资深短剧/漫剧编剧。用户给你一段碎片化的灵感" in fake_llm.stream_calls[-1]["system"]


async def test_expand_use_reference_feeds_previous_script_and_anchors(client, make_project, fake_llm):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand", json={"idea": "第一版灵感"})
    await client.post(f"/api/projects/{p['id']}/split", json={})
    chars = (await client.post(f"/api/projects/{p['id']}/characters/extract", json={})).json()["characters"]

    r = await client.post(f"/api/projects/{p['id']}/expand", json={"idea": "结局改成开放式", "use_reference": True})
    done = _parse_sse(r.text)[-1][1]
    assert done["version"] == 2

    call = fake_llm.stream_calls[-1]
    assert "在上一版基础上改出新的一版" in call["system"]  # 修订提示词
    user = call["user"]
    assert user.startswith("【上一版剧本（v1）】")
    assert "# 剧本：合租" in user  # 上一版全文进 user
    assert f"- {chars[0]['name']}：{chars[0]['anchor']}" in user  # 角色锚点逐字
    assert "【修改要求】\n结局改成开放式" in user
    # 修订不动 project.idea
    project = next(x for x in (await client.get("/api/projects")).json() if x["id"] == p["id"])
    assert project["idea"] == "第一版灵感"
    # 对话日志 meta 带 mode/base_version
    msgs = (await client.get(f"/api/projects/{p['id']}/chat_messages")).json()["messages"]
    assert msgs[-1]["meta"]["mode"] == "revise" and msgs[-1]["meta"]["base_version"] == 1


async def test_expand_use_reference_without_script_409(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/expand", json={"use_reference": True})
    assert r.status_code == 409


# ---- PATCH /projects ----
async def test_patch_project_name_and_style(client, make_project):
    p = await make_project()
    r = await client.patch(f"/api/projects/{p['id']}", json={"style_config": {"style_anchor": "日系漫剧，低饱和冷色"}})
    assert r.status_code == 200
    assert r.json()["style_config"] == {"style_anchor": "日系漫剧，低饱和冷色"}
    r = await client.patch(f"/api/projects/{p['id']}", json={"name": "新名字"})
    assert r.json()["name"] == "新名字"
    # 只改 name 不动 style_config
    assert r.json()["style_config"] == {"style_anchor": "日系漫剧，低饱和冷色"}
    assert (await client.patch("/api/projects/9999", json={"name": "x"})).status_code == 404
    assert (await client.patch(f"/api/projects/{p['id']}", json={"name": ""})).status_code == 422


# ---- P5 导出三件套 ----
def test_speak_and_timestamp():
    assert _speak("男生：怎么是你？") == ("男生", "怎么是你？")
    assert _speak("旁白:这就是以后要生活的城市") == ("旁白", "这就是以后要生活的城市")
    assert _speak("这是一句没有前缀的旁白") == ("旁白", "这是一句没有前缀的旁白")
    assert _ts(0) == "00:00:00,000" and _ts(3723.456) == "01:02:03,456"


async def test_export_contains_video_plan_files(client, seeded_templates, fake_comfy):
    p, _sb, _shots, _chars = await _project_fully_prepared(client, fake_comfy, seeded_templates)
    r = await client.post(f"/api/projects/{p['id']}/export")
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(zf.namelist())
    assert {"voice_script.md", "edit_plan.json", "subtitles.srt"} <= names

    plan = json.loads(zf.read("edit_plan.json"))
    # FakeLLM 固定数据：3 镜时长 4/3/5 → 总长 12s；首镜已出图
    assert plan["total_duration_sec"] == 12.0
    assert [s["label"] for s in plan["shots"]] == ["S01_01", "S01_02", "S02_01"]
    assert plan["shots"][0]["start"] == 0.0 and plan["shots"][0]["end"] == 4.0
    assert plan["shots"][1]["start"] == 4.0 and plan["shots"][2]["end"] == 12.0
    assert plan["shots"][0]["has_image"] is True and plan["shots"][1]["has_image"] is False
    assert plan["placeholders"] == ["S01_02", "S02_01"]
    assert plan["shots"][2]["cues"] == [{"speaker": "男生", "text": "怎么是你？", "start": 7.0, "end": 12.0}]
    assert plan["sfx"] == [{"at_sec": 0.0, "label": "S01_01", "sfx": "车站广播"},
                           {"at_sec": 7.0, "label": "S02_01", "sfx": "门铃"}]
    assert plan["transitions"][0] == {"at_sec": 4.0, "from": "S01_01", "to": "S01_02", "type": "硬切"}

    srt = zf.read("subtitles.srt").decode("utf-8")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:04,000\n旁白：这就是以后要生活的城市\n")
    assert "3\n00:00:07,000 --> 00:00:12,000\n男生：怎么是你？" in srt

    voice = zf.read("voice_script.md").decode("utf-8")
    assert "## 角色音色参考" in voice and voice.count("[S0") == 3
    assert "**男生**（惊讶）：怎么是你？" in voice

    report = json.loads(zf.read("report.json"))
    assert report["video_plan"] == {
        "voice_lines": 3, "total_duration_sec": 12.0,
        "files": ["voice_script.md", "edit_plan.json", "subtitles.srt", "video_prompts.json"],
    }

    # P14 素材包：只列已出图镜（首镜 S01_01），缺图镜进 skipped_placeholders
    vp = json.loads(zf.read("video_prompts.json"))
    assert vp["shot_count"] == 1
    assert [s["label"] for s in vp["shots"]] == ["S01_01"]
    assert vp["shots"][0]["first_frame"] == "shots/S01_01.png"
    assert vp["shots"][0]["motion"] and vp["shots"][0]["negative"]
    assert vp["skipped_placeholders"] == ["S01_02", "S02_01"]
