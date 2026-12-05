"""P3 端点：出角色图/镜头图（可重抽、dry_run 兜底）、资产列表/文件/导入、基准图、health、工坊端点。"""
import json
from pathlib import Path

import pytest

from app.comfy import templates as T
from app.services.prompt_factory import (
    BREAK,
    CHARACTER_SHEET_TAGS,
    build_character_image_prompt,
    build_shot_image_prompt,
    english_tags,
    involved_characters,
    people_tags,
    style_tags,
)
from tests.fakes import PNG_1X1


def _parse_sse(text: str) -> list[tuple[str, str]]:
    """P4：split 改 SSE 后统一解析（data 已 JSON 解码）。"""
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


async def _project_with_split(client, style=None):
    body = {"name": "远城合租", "idea": "一个合租故事"}
    if style:
        body["style_config"] = style
    p = (await client.post("/api/projects", json=body)).json()
    await client.post(f"/api/projects/{p['id']}/expand", json={})
    split_resp = await client.post(f"/api/projects/{p['id']}/split", json={})
    sb = _parse_sse(split_resp.text)[-1][1]  # done.data
    chars = (await client.post(f"/api/projects/{p['id']}/characters/extract", json={})).json()["characters"]
    return p, sb["scenes"][0]["shots"][0], chars


async def _prompt_char(client, cid):
    r = await client.post(f"/api/characters/{cid}/prompt", json={})
    assert r.status_code == 200
    return r.json()


# ---- prompt_factory（纯函数）----
def test_english_tags_keeps_only_ascii_terms_and_drops_chinese():
    text = "23岁男，黑色短碎发，日系漫剧\n1boy, short black hair, gray hoodie\nstanding, full body"
    assert english_tags(text) == "1boy, short black hair, gray hoodie, standing, full body"
    # P4.9：中文词条不再兜底原样（CLIP 是英文训练的，中文只占额度添噪）
    assert english_tags("纯中文") == ""
    assert english_tags("1girl, 长发, long hair") == "1girl, long hair"  # 词条级过滤
    assert english_tags("") == "" and english_tags(None) == ""


def test_style_tags_skip_placeholder_and_chinese_only_style():
    class P:
        style_config = {"style_anchor": "日系赛璐璐"}

    # P13.4：纯中文画风不再被整段丢弃（丢弃 = 没有画风控制，模型自由发挥成重墨线漫画）
    assert style_tags(P) == "cel shading, japanese anime style, anime screencap, soft shading, pastel colors"
    P.style_config = {"style_anchor": "日系赛璐璐\nanime style, cel shading"}
    assert style_tags(P) == "anime style, cel shading"
    P.style_config = {"style_suffix": "anime style"}  # 老键名也认
    assert style_tags(P) == "anime style"
    P.style_config = None
    assert style_tags(P) == ""


def test_build_character_prompt_is_sheet_plus_english_tags_verbatim():
    class C:
        appearance_prompt = "23岁男，黑色短碎发\n1boy, short black hair, gray hoodie"
        negative_prompt = "低质量，畸形"  # 纯中文负向 → 丢弃

    class P:
        style_config = {"style_anchor": "anime style"}

    out = build_character_image_prompt(C, P)
    assert out["prompt"] == f"1boy, short black hair, gray hoodie, {CHARACTER_SHEET_TAGS}, anime style"
    assert out["negative"] == ""
    assert "黑色短碎发" not in out["prompt"]  # 中文不进 CLIP


def test_involved_characters_explicit_ids_or_name_match():
    class S:
        image_desc = "林川拖着行李箱仰望高楼"
        dialogue = "苏晚：进来吧"

    class C:
        def __init__(self, i, n):
            self.id, self.name, self.appearance_prompt, self.negative_prompt = i, n, "1person", ""

    chars = [C(1, "林川"), C(2, "苏晚"), C(3, "前房东")]
    assert [c.id for c in involved_characters(S, chars, None)] == [1, 2]
    assert [c.id for c in involved_characters(S, chars, [3])] == [3]
    S.image_desc, S.dialogue = "", ""
    assert involved_characters(S, chars, None) == []


def test_build_shot_prompt_breaks_between_characters():
    class S:
        image_prompt_en = "train station exit, luggage, wide shot"

    class C:
        def __init__(self, ap, neg=""):
            self.appearance_prompt, self.negative_prompt = ap, neg

    class P:
        style_config = {"style_anchor": "anime style"}

    # 画风/画面在前，角色外貌各自 BREAK 分段（防身份串味）
    out = build_shot_image_prompt(S, P, [C("中文\n1boy, short black hair")])
    assert out["prompt"] == "anime style, train station exit, luggage, wide shot, BREAK, 1boy, short black hair"
    # P13.4：镜头图统一挡掉「重墨线漫画分镜」观感，负向词里必然带风格负向
    assert "thick outlines" in out["negative"]

    two = build_shot_image_prompt(
        S, P, [C("1boy, black hair", "lowres, 畸形"), C("1girl, long hair")]
    )
    assert two["prompt"].count(BREAK) == 2
    assert two["negative"].startswith("lowres")  # 中文负向词条被丢弃，风格负向追加在后


def test_people_tags_count_and_gender_inference():
    class C:
        def __init__(self, ap):
            self.appearance_prompt = ap

    assert people_tags([C("1girl, long hair")]) == ""  # 单人不需要人数标签
    assert people_tags([]) == ""
    two = people_tags([C("27 years old, female, black hair"), C("28-year-old man, short hair")])
    assert two == "2people, 1girl, 1boy"
    same = people_tags([C("1girl, long hair"), C("1girl, short hair")])
    assert same == "2people, 2girls"
    # 性别推不出时只给人数
    assert people_tags([C("black hair"), C("blond hair")]) == "2people"


def test_resolve_template_name_prefers_region_template_for_two_people(tmp_path, monkeypatch):
    from app.comfy import templates as T
    from app.forge.builder import build_hires, build_txt2img
    from app.services.image_service import resolve_template_name

    monkeypatch.setattr(T, "WORKFLOWS_DIR", tmp_path / "workflows")
    assert resolve_template_name("shot") == "shot"
    d = {"model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
         "width": 512, "height": 768, "positive_prefix": "masterpiece", "negative": "lowres"}
    T.save_template("shot_hires", "shot", "lite", d, build_hires(d), "lowres")
    assert resolve_template_name("shot", people=1) == "shot_hires"
    T.save_template("shot_hires2", "shot", "lite", d, build_hires(d, regions=True), "lowres")
    assert resolve_template_name("shot", people=2) == "shot_hires2"  # 双人优先进区域模板
    assert resolve_template_name("shot", people=1) == "shot_hires"
    assert resolve_template_name("shot", "custom", people=2) == "custom"  # 显式指定最高优先


def test_render_workflow_fills_region_prompts():
    from app.comfy.templates import WorkflowTemplate
    from app.forge.builder import build_hires
    from app.services.image_service import render_workflow

    d = {"model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
         "width": 512, "height": 768, "positive_prefix": "masterpiece", "negative": "lowres"}
    tpl = WorkflowTemplate(
        name="t", kind="shot", hardware_tier="lite", created_at="x",
        decision=d, default_negative="lowres", workflow=build_hires(d, regions=True),
    )
    prompts = {
        "prompt": "night street, BREAK, 1girl, x, BREAK, 1boy, y",
        "head": "night street", "characters": ["1girl, x", "1boy, y"], "negative": "bad",
    }
    out = render_workflow(tpl, prompts, seed=1)
    assert out["workflow"]["4"]["inputs"]["text"] == "masterpiece, night street"  # 全局只放画面
    assert out["workflow"]["30"]["inputs"]["text"] == "1girl, x"
    assert out["workflow"]["32"]["inputs"]["text"] == "1boy, y"
    assert out["prompt"].startswith("masterpiece, night street")  # 记录仍留整段，便于对照


# ---- health ----
async def test_comfy_health_online_and_offline(client, fake_comfy):
    r = await client.get("/api/comfy/health")
    assert r.status_code == 200
    body = r.json()
    assert body["device"] == "fake RTX 3060 Laptop" and body["templates"] == []
    assert body["tier_label"] == "≤12G 轻量档（SD1.5 / SDXL）"
    fake_comfy.online = False
    body = (await client.get("/api/comfy/health")).json()
    assert body["online"] is False and "ComfyUI 未就绪" in body["error"] and body["base_url"].startswith("http://")


# ---- 角色图 ----
async def test_character_generate_needs_prompt_then_writes_asset(client, fake_comfy, seeded_templates, tmp_path):
    seeded_templates()
    _, _, chars = await _project_with_split(client, {"style_suffix": "anime style"})
    cid = chars[0]["id"]
    r = await client.post(f"/api/characters/{cid}/generate", json={})
    assert r.status_code == 409 and "形象提示词" in r.json()["detail"]

    await _prompt_char(client, cid)
    r = await client.post(f"/api/characters/{cid}/generate", json={"seed": 123})
    assert r.status_code == 200, r.text
    asset = r.json()
    assert asset["kind"] == "character" and asset["ref_id"] == cid and asset["seed"] == 123
    assert asset["template_name"] == "character" and asset["url"] == f"/api/assets/{asset['id']}/file"
    assert asset["meta"]["model"] == {"loader": "DiffusersLoader", "model_path": "anything-v5"}
    assert asset["meta"]["prompt_id"] == "prompt-00000001"
    sent = fake_comfy.submitted[0]
    assert sent["4"]["inputs"]["text"].startswith("masterpiece, best quality, young woman, black straight hair")
    assert CHARACTER_SHEET_TAGS in sent["4"]["inputs"]["text"] and sent["4"]["inputs"]["text"].endswith("anime style")
    # P4.9：负向只保留英文词条，中文（"低质量"）被丢弃
    assert "低质量" not in sent["5"]["inputs"]["text"]
    assert "lowres, bad anatomy" in sent["5"]["inputs"]["text"]
    file = tmp_path / asset["file_path"]
    assert file.read_bytes() == PNG_1X1 and file.parent.name == str(asset["project_id"])

    # 第一张图默认成为基准图
    c = (await client.get(f"/api/projects/{asset['project_id']}/characters")).json()["characters"]
    assert next(x for x in c if x["id"] == cid)["ref_asset_id"] == asset["id"]

    got = await client.get(asset["url"])
    assert got.status_code == 200 and got.content == PNG_1X1 and got.headers["content-type"] == "image/png"


async def test_character_generate_dry_run_returns_filled_workflow_without_submitting(client, seeded_templates):
    seeded_templates()
    _, _, chars = await _project_with_split(client)
    await _prompt_char(client, chars[0]["id"])
    r = await client.post(f"/api/characters/{chars[0]['id']}/generate", json={"dry_run": True, "seed": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["dry_run"] is True and body["seed"] == 5 and "{{" not in json.dumps(body["workflow"])
    assert body["workflow"]["7"]["inputs"]["seed"] == 5 and body["workflow"]["4"]["inputs"]["text"] == body["prompt"]


async def test_character_generate_503_when_comfy_offline(client, fake_comfy, seeded_templates):
    seeded_templates()
    _, _, chars = await _project_with_split(client)
    await _prompt_char(client, chars[0]["id"])
    fake_comfy.online = False
    r = await client.post(f"/api/characters/{chars[0]['id']}/generate", json={})
    assert r.status_code == 503 and "ComfyUI 未就绪" in r.json()["detail"]


async def test_character_generate_404_and_409_without_template(client):
    r = await client.post("/api/characters/999/generate", json={})
    assert r.status_code == 404
    _, _, chars = await _project_with_split(client)
    await _prompt_char(client, chars[0]["id"])
    r = await client.post(f"/api/characters/{chars[0]['id']}/generate", json={})
    assert r.status_code == 409 and "模板" in r.json()["detail"]


async def test_character_generate_502_when_job_fails(client, fake_comfy, seeded_templates):
    seeded_templates()
    _, _, chars = await _project_with_split(client)
    await _prompt_char(client, chars[0]["id"])
    fake_comfy.fail_job = True
    r = await client.post(f"/api/characters/{chars[0]['id']}/generate", json={})
    assert r.status_code == 502 and "CUDA out of memory" in r.json()["detail"]


# ---- 镜头图 ----
async def test_shot_generate_reseed_keeps_old_assets_and_updates_status(client, fake_comfy, seeded_templates, tmp_path):
    seeded_templates()
    p, shot, chars = await _project_with_split(client, {"style_anchor": "anime style"})
    await _prompt_char(client, chars[0]["id"])
    sid = shot["id"]
    r1 = await client.post(f"/api/shots/{sid}/generate", json={"seed": 1, "character_ids": [chars[0]["id"]]})
    assert r1.status_code == 200, r1.text
    r2 = await client.post(f"/api/shots/{sid}/generate", json={"seed": 2})
    assert r2.status_code == 200
    assert r1.json()["id"] != r2.json()["id"]
    sent = fake_comfy.submitted[0]["4"]["inputs"]["text"]
    assert sent.startswith("masterpiece, best quality, anime style")  # 画风前置
    assert shot["image_prompt_en"] in sent
    assert f"BREAK, young woman, black straight hair" in sent  # 多角色分段，角色在 BREAK 之后
    assert fake_comfy.submitted[1]["4"]["inputs"]["text"] != sent  # 重抽换了角色匹配结果（无 ids 时按名字）

    lst = (await client.get(f"/api/projects/{p['id']}/assets", params={"kind": "shot", "ref_id": sid})).json()["assets"]
    assert [a["id"] for a in lst] == [r2.json()["id"], r1.json()["id"]]  # 旧图保留，倒序
    files = list((tmp_path / lst[0]["file_path"]).parent.glob(f"shot_{sid}_*.png"))
    assert len(files) == 2
    sb = (await client.get(f"/api/projects/{p['id']}/storyboard")).json()
    s = sb["scenes"][0]["shots"][0]
    assert s["status"] == "generated" and s["prompt"] == r2.json()["prompt"]
    # 分镜表回填每镜最新出图（重抽后应指向 r2），前端卡片据此显示缩略图
    assert s["asset_id"] == r2.json()["id"]
    assert s["asset_url"] == f"/api/assets/{r2.json()['id']}/file"


async def test_shot_generate_prefers_hires_template(client, fake_comfy, seeded_templates):
    """P4.9：验收过 `shot_hires` 后，出图自动优先进两段式高清模板。"""
    from app.forge.builder import build_hires

    seeded_templates()
    p, shot, chars = await _project_with_split(client, {"style_anchor": "anime style"})
    await _prompt_char(client, chars[0]["id"])
    d = {
        "model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
        "width": 512, "height": 768, "steps": 26, "cfg": 7.0,
        "sampler": "dpmpp_2m", "scheduler": "karras",
        "positive_prefix": "masterpiece, best quality", "negative": "lowres",
        "upscale_by": 1.5, "hires_steps": 12, "hires_denoise": 0.5, "source": "rule",
    }
    T.save_template("shot_hires", "shot", "lite", d, build_hires(d), "lowres")

    r = await client.post(f"/api/shots/{shot['id']}/generate", json={"seed": 1})
    assert r.status_code == 200, r.text
    assert r.json()["template_name"] == "shot_hires"
    assert fake_comfy.submitted[-1]["8"]["class_type"] == "LatentUpscaleBy"


async def test_shot_generate_409_without_english_tag(client, db_session_factory, seeded_templates):
    """老项目镜头没有 image_prompt_en（老 split 产出）→ 409 提示重跑 split。"""
    seeded_templates()
    _, shot, _ = await _project_with_split(client)
    from sqlalchemy import update
    from app.models.tables import Shot
    async with db_session_factory() as db:
        await db.execute(update(Shot).where(Shot.id == shot["id"]).values(image_prompt_en=""))
        await db.commit()
    r = await client.post(f"/api/shots/{shot['id']}/generate", json={})
    assert r.status_code == 409 and "重跑一次 split" in r.json()["detail"]


# ---- 基准图 / 导入 ----
async def test_character_ref_and_asset_import(client, seeded_templates):
    seeded_templates()
    p, shot, chars = await _project_with_split(client)
    await _prompt_char(client, chars[0]["id"])
    await _prompt_char(client, chars[1]["id"])
    a1 = (await client.post(f"/api/characters/{chars[0]['id']}/generate", json={})).json()
    a2 = (await client.post(f"/api/characters/{chars[1]['id']}/generate", json={})).json()
    assert a1["ref_id"] == chars[0]["id"] and a2["ref_id"] == chars[1]["id"]
    r = await client.post(f"/api/characters/{chars[0]['id']}/ref", json={"asset_id": a2["id"]})
    assert r.status_code == 409  # 不是这个角色的图
    r = await client.post(f"/api/characters/{chars[0]['id']}/ref", json={"asset_id": a1["id"]})
    assert r.status_code == 200
    r = await client.post("/api/characters/999/ref", json={"asset_id": a1["id"]})
    assert r.status_code == 404

    files = {"file": ("manual.png", PNG_1X1, "image/png")}
    r = await client.post("/api/assets/import", data={"project_id": p["id"], "kind": "shot", "ref_id": shot["id"], "prompt": "manual"},
                          files=files)
    assert r.status_code == 201, r.text
    assert r.json()["template_name"] == "manual" and r.json()["seed"] is None and "manual" in r.json()["file_path"]
    r = await client.post("/api/assets/import", data={"project_id": p["id"], "kind": "poster", "ref_id": 1}, files=files)
    assert r.status_code == 422
    r = await client.post("/api/assets/import", data={"project_id": p["id"], "kind": "shot", "ref_id": 1},
                          files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 422
    assert (await client.get("/api/assets/999/file")).status_code == 404


# ---- P13.1：portrait 只在首次自动采用，覆盖要显式 adopt ----
async def test_first_portrait_adopted_second_is_only_candidate(client, seeded_templates):
    """重出一张更差的 portrait 不能把用户认可过的那张顶掉（实测 184 顶掉 175）。"""
    seeded_templates()
    _, _, chars = await _project_with_split(client, {"style_suffix": "anime style"})
    cid = chars[0]["id"]
    await _prompt_char(client, cid)

    r1 = await client.post(f"/api/characters/{cid}/generate?portrait=true", json={"seed": 1})
    assert r1.status_code == 200, r1.text
    first = r1.json()
    assert first["portrait_adopted"] is True
    assert first["portrait_asset_id"] == first["id"]

    r2 = await client.post(f"/api/characters/{cid}/generate?portrait=true", json={"seed": 2})
    second = r2.json()
    assert second["portrait_adopted"] is False
    assert second["candidate_portrait_asset_id"] == second["id"]
    assert second["portrait_asset_id"] == first["id"]  # 旧参考图仍是旧的

    r3 = await client.post(
        f"/api/characters/{cid}/generate?portrait=true&adopt=true", json={"seed": 3}
    )
    third = r3.json()
    assert third["portrait_adopted"] is True
    assert third["portrait_asset_id"] == third["id"]


async def test_non_portrait_character_image_never_touches_portrait(
    client, seeded_templates, db_session_factory
):
    """三视图定稿稿只写 ref_asset_id，不能动 portrait（两者用途不同）。"""
    from app.models.tables import Character

    seeded_templates()
    _, _, chars = await _project_with_split(client, {"style_suffix": "anime style"})
    cid = chars[0]["id"]
    await _prompt_char(client, cid)

    p = (await client.post(f"/api/characters/{cid}/generate?portrait=true", json={"seed": 5})).json()
    await client.post(f"/api/characters/{cid}/generate", json={"seed": 6})

    async with db_session_factory() as db:
        row = await db.get(Character, cid)
        assert row.portrait_asset_id == p["id"]
        assert row.ref_asset_id is not None and row.ref_asset_id != p["id"]
