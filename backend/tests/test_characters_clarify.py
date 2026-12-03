"""P2 角色链路测试：extract → clarify SSE（question→done）→ 提示词生成。"""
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


async def test_extract_characters_without_script_returns_409(client, make_project):
    p = await make_project()
    resp = await client.post(f"/api/projects/{p['id']}/characters/extract")
    assert resp.status_code == 409
    assert "expand" in resp.json()["detail"]


async def test_extract_characters_persists(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    resp = await client.post(f"/api/projects/{p['id']}/characters/extract")
    assert resp.status_code == 200
    chars = resp.json()["characters"]
    assert [c["name"] for c in chars] == ["林远", "苏晴"]
    assert chars[0]["anchor"] == "22岁男性，短黑发，白衬衫，牛仔裤"
    assert chars[0]["props"] == ["笔记本电脑", "行李箱"]
    # 列表端点读同一批数据
    listed = (await client.get(f"/api/projects/{p['id']}/characters")).json()
    assert [c["name"] for c in listed["characters"]] == ["林远", "苏晴"]


async def test_extract_twice_replaces(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    await client.post(f"/api/projects/{p['id']}/characters/extract")
    await client.post(f"/api/projects/{p['id']}/characters/extract")
    listed = (await client.get(f"/api/projects/{p['id']}/characters")).json()
    assert len(listed["characters"]) == 2  # 覆盖式，不重复


async def test_clarify_question_then_done(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    chars = (await client.post(f"/api/projects/{p['id']}/characters/extract")).json()["characters"]
    char_id = chars[1]["id"]
    topic = f"character:{char_id}"

    # 首轮：progress → agent 判断信息不足 → question
    r1 = await client.post(f"/api/projects/{p['id']}/clarify", json={"topic": topic})
    assert r1.status_code == 200
    ev1 = _parse_sse(r1.text)
    assert [e for e, _ in ev1] == ["progress", "question"]
    assert ev1[0][1]["phase"] == "requesting"  # P4 逐轮进度事件（问答面板等待态）
    q = ev1[1][1]["question"]
    assert q
    assert ev1[1][1]["session_id"] > 0

    # 第二轮：带回答 → agent 判定齐了 → done，画像落库
    r2 = await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": topic, "answer": "齐肩黑发，米色针织衫"}
    )
    ev2 = _parse_sse(r2.text)
    assert [e for e, _ in ev2] == ["progress", "done"]
    assert ev2[1][1]["character_id"] == char_id

    listed = (await client.get(f"/api/projects/{p['id']}/characters")).json()["characters"]
    su = next(c for c in listed if c["id"] == char_id)
    assert "齐肩黑直发" in su["anchor"]
    assert "口头禅" in su["bio"]
    assert "negative" in su or "negative_prompt" in su  # 画像含负面词落库


async def test_clarify_invalid_character_emits_error(client, make_project):
    p = await make_project()
    resp = await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": "character:9999"}
    )
    events = _parse_sse(resp.text)
    assert events[0][0] == "error"
    assert "not found" in events[0][1]["detail"]


async def test_clarify_script_topic_roundtrip(client, make_project):
    """P4：script topic 走同一状态机（question→done），qa 落库。"""
    p = await make_project()
    r1 = await client.post(f"/api/projects/{p['id']}/clarify", json={"topic": "script"})
    ev1 = _parse_sse(r1.text)
    assert ev1[-1][0] == "question"
    assert ev1[-1][1]["topic"] == "script"

    r2 = await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": "script", "answer": "轻松日常喜剧"}
    )
    ev2 = _parse_sse(r2.text)
    done = ev2[-1][1]
    assert done["topic"] == "script" and done["status"] == "done"
    assert done["character_id"] is None and done["shot_id"] is None


async def test_clarify_shot_topic_updates_image_prompt(client, make_project):
    """P4：shot:{id} done 顺带产出新英文 tag 覆盖 shots.image_prompt_en（零额外调用）。"""
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    old_tag = "1boy, backpack, looking back at city, station square, overcast sky, low saturation cool tone, suitcase"
    split_data = (await client.post(f"/api/projects/{p['id']}/split", json={})).text
    scenes = _parse_sse(split_data)[-1][1]["scenes"]
    shot = scenes[0]["shots"][0]
    assert shot["image_prompt_en"] == old_tag
    topic = f"shot:{shot['id']}"

    r1 = await client.post(f"/api/projects/{p['id']}/clarify", json={"topic": topic})
    ev1 = _parse_sse(r1.text)
    assert ev1[-1][0] == "question"

    r2 = await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": topic, "answer": "改成夜晚暖光，逆光剪影"}
    )
    ev2 = _parse_sse(r2.text)
    done = ev2[-1][1]
    assert done["topic"] == topic and done["shot_id"] == shot["id"]
    new_tag = done["image_prompt_en"]
    assert "night" in new_tag and new_tag != old_tag

    # 落库验证：storyboard 里该镜头的英文 tag 已被覆盖
    sb = (await client.get(f"/api/projects/{p['id']}/storyboard")).json()
    updated = next(
        s for sc in sb["scenes"] for s in sc["shots"] if s["id"] == shot["id"]
    )
    assert updated["image_prompt_en"] == new_tag


async def test_clarify_shot_topic_invalid_emits_error(client, make_project):
    p = await make_project()
    resp = await client.post(
        f"/api/projects/{p['id']}/clarify", json={"topic": "shot:9999"}
    )
    events = _parse_sse(resp.text)
    assert events[0][0] == "error"
    assert "not found" in events[0][1]["detail"]


async def test_character_prompt_endpoint(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand")
    chars = (await client.post(f"/api/projects/{p['id']}/characters/extract")).json()["characters"]
    char_id = chars[0]["id"]

    resp = await client.post(f"/api/characters/{char_id}/prompt")
    assert resp.status_code == 200
    data = resp.json()
    assert "日系漫剧" in data["appearance_prompt"]
    assert data["negative"]

    listed = (await client.get(f"/api/projects/{p['id']}/characters")).json()["characters"]
    c0 = next(c for c in listed if c["id"] == char_id)
    assert c0["appearance_prompt"] == data["appearance_prompt"]
    assert c0["negative_prompt"] == data["negative"]


async def test_character_prompt_404(client):
    assert (await client.post("/api/characters/9999/prompt")).status_code == 404
