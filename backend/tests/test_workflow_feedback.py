"""P5.3 看图反馈闭环：inspect_image 读真实参数、update_workflow 按反馈调参、成图推回对话。"""
import base64
import json

from tests.test_chat_agent import _script
from tests.test_generate import _parse_sse, _project_with_split
from tests.test_workflows import _create


def _tool_result(fake_llm) -> dict:
    """最后一次规划调用里带的 tool 消息内容（工具真实返回）。"""
    msgs = fake_llm.tool_plans[-1]["messages"]
    row = next(m for m in reversed(msgs) if m.get("role") == "tool")
    return json.loads(row["content"])


async def test_inspect_image_reports_real_params(client, fake_llm, fake_comfy, seeded_templates):
    seeded_templates()
    p, shot, _ = await _project_with_split(client, {"style_anchor": "anime style"})
    wf = (await _create(client, name="巡检版", mode="hires")).json()
    await client.post(f"/api/workflows/{wf['id']}/activate", json={"active": True})
    gen = await client.post(f"/api/shots/{shot['id']}/generate", json={"seed": 3})
    asset_id = gen.json()["id"]

    _script(fake_llm, [[{"name": "inspect_image", "args": {"asset_id": asset_id}}]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "这张图是什么参数？"})
    assert _parse_sse(r.text)[-1][0] == "done"

    data = _tool_result(fake_llm)
    assert data["asset"]["id"] == asset_id
    assert data["asset"]["label"] == "S01-01"
    # 落盘实际像素从 PNG 头读（替身图是 1x1），不等于 spec 里的 512x768
    assert data["actual_pixels"]["width"] == 1 and data["actual_pixels"]["height"] == 1
    assert data["generation"]["seed"] == 3
    assert data["generation"]["workflow"] == "巡检版"
    assert [w["name"] for w in data["active_workflows"]] == ["巡检版"]


async def test_update_workflow_applies_feedback_and_bumps_version(client, fake_llm):
    p = (await client.post("/api/projects", json={"name": "P", "idea": "灵感"})).json()
    wf = (await _create(client, name="要改的", mode="hires")).json()
    await client.post(f"/api/workflows/{wf['id']}/activate", json={"active": True})

    _script(fake_llm, [[{
        "name": "update_workflow",
        "args": {"kind": "shot", "steps": 32, "upscale_by": 1.35,
                 "region_strength": 0.8, "feedback": "脸崩、偏糊"},
    }]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "这张糊了，帮我把细节加强"})
    assert _parse_sse(r.text)[-1][0] == "done"

    result = _tool_result(fake_llm)
    assert {c["key"] for c in result["changed"]} >= {"steps", "upscale_by", "region_strength"}

    detail = (await client.get(f"/api/workflows/{wf['id']}")).json()
    assert detail["version"] == 2
    assert detail["spec"]["steps"] == 32
    assert detail["spec"]["upscale_by"] == 1.35
    assert detail["spec"]["region_strength"] == 0.8
    assert detail["spec"]["feedback"][-1]["note"] == "脸崩、偏糊"
    assert detail["status"] == "active"  # 改完仍启用


async def test_update_workflow_rejects_empty_change(client, fake_llm):
    from tests.test_workflows import SPEC

    p = (await client.post("/api/projects", json={"name": "P2", "idea": "灵感"})).json()
    full = {**SPEC, "arch": "sd15", "tier": "lite", "upscale_by": 1.5, "hires_steps": 12,
            "hires_denoise": 0.5, "region_strength": 0.75, "freeu": True}
    await _create(client, name="没得改", spec=full)
    _script(fake_llm, [[{"name": "update_workflow", "args": {"name": "没得改", "kind": "shot"}}]])
    await client.post(f"/api/projects/{p['id']}/chat", json={"text": "改一下工作流"})
    assert "没有可改的项" in _tool_result(fake_llm)["error"]


async def test_chat_pushes_generated_image_to_frontend(
    client, fake_llm, fake_comfy, seeded_templates
):
    seeded_templates()
    p, shot, _ = await _project_with_split(client, {"style_anchor": "anime style"})
    _script(fake_llm, [[{"name": "generate_shot_image", "args": {"shot_id": shot["id"], "seed": 9}}]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "把第 1 镜出了"})
    events = _parse_sse(r.text)
    assert events[-1][0] == "done"
    images = [d for e, d in events if e == "image"]
    assert len(images) == 1
    assert images[0]["url"].startswith("/api/assets/")
    assert images[0]["label"] == "镜头图"


async def test_update_shot_prompt_changes_next_generation(client, fake_llm, fake_comfy, seeded_templates):
    """P5.6：提示词由助手自己改——改完重出，提交给 ComfyUI 的工作流里就是新 tag。"""
    seeded_templates()
    p, shot, _ = await _project_with_split(client, {"style_anchor": "anime style"})
    new_tags = "1boy, black turtleneck, dark gray down jacket, holding service slip, apartment corridor"

    _script(fake_llm, [
        [{"name": "update_shot_prompt", "args": {"shot_id": shot["id"], "image_prompt_en": new_tags}}],
        [{"name": "generate_shot_image", "args": {"shot_id": shot["id"], "seed": 6}}],
    ])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "林川穿错了，改提示词再出一版"})
    assert _parse_sse(r.text)[-1][0] == "done"

    sb = (await client.get(f"/api/projects/{p['id']}/storyboard")).json()
    assert sb["scenes"][0]["shots"][0]["image_prompt_en"] == new_tags
    assert "holding service slip" in json.dumps(fake_comfy.submitted[-1], ensure_ascii=False)


async def test_update_shot_prompt_rejects_chinese_and_noop(client, fake_llm):
    p, shot, _ = await _project_with_split(client, None)

    _script(fake_llm, [[{
        "name": "update_shot_prompt",
        "args": {"shot_id": shot["id"], "image_prompt_en": "1boy, 黑色高领"},
    }]])
    await client.post(f"/api/projects/{p['id']}/chat", json={"text": "改一下提示词"})
    assert "只能用英文 tag" in _tool_result(fake_llm)["error"]

    # 新旧相同 → 明确拒绝，避免模型谎报「已改」
    same = shot["image_prompt_en"]
    _script(fake_llm, [[{
        "name": "update_shot_prompt",
        "args": {"shot_id": shot["id"], "image_prompt_en": same},
    }]])
    await client.post(f"/api/projects/{p['id']}/chat", json={"text": "再改一次"})
    assert "没有改动" in _tool_result(fake_llm)["error"]


async def test_update_character_prompt_updates_appearance(client, fake_llm, fake_comfy, seeded_templates):
    """P5.6：改形象词后自动重出基准图，角色卡不再停在旧脸。"""
    seeded_templates()
    p, shot, chars = await _project_with_split(client, None)
    target = chars[0]
    _script(fake_llm, [[{
        "name": "update_character_prompt",
        "args": {"name": target["name"], "appearance_prompt": "1boy, black turtleneck, dark gray down jacket"},
    }]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "把男主衣服改成黑高领"})
    result = _tool_result(fake_llm)
    assert result["character_id"] == target["id"]
    assert result["regenerated"] is True, result
    assert result["ref_asset_id"]

    images = [d for e, d in _parse_sse(r.text) if e == "image"]
    assert images and images[0]["label"] == "角色新基准图"

    got = (await client.get(f"/api/projects/{p['id']}/characters")).json()["characters"]
    row = next(c for c in got if c["id"] == target["id"])
    assert row["appearance_prompt"].startswith("1boy, black turtleneck")
    assert row["ref_asset_id"] == result["ref_asset_id"]


async def test_generated_image_is_attached_for_model_to_see(    client, fake_llm, fake_comfy, seeded_templates
):
    """P5.4：成图以 image_url 内容块附在上下文里（deepseek-flash 可直接读图）。"""
    seeded_templates()
    p, shot, _ = await _project_with_split(client, {"style_anchor": "anime style"})
    _script(fake_llm, [[{"name": "generate_shot_image", "args": {"shot_id": shot["id"], "seed": 11}}]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "把第 1 镜出了"})
    assert _parse_sse(r.text)[-1][0] == "done"

    last = fake_llm.tool_plans[-1]["messages"][-1]
    assert last["role"] == "user" and isinstance(last["content"], list)
    block = next(b for b in last["content"] if b.get("type") == "image_url")
    url = block["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1])[:8] == b"\x89PNG\r\n\x1a\n"


async def test_generate_shot_can_force_workflow_and_reports_expected(
    client, fake_llm, fake_comfy, seeded_templates
):
    """P5.5：出图可强制指定工作流（绕过按人数自动选），并把「这镜该有谁」回给模型核对。"""
    seeded_templates()
    p, shot, _ = await _project_with_split(client, {"style_anchor": "anime style"})
    wf = (await _create(client, name="强制款", mode="txt2img")).json()

    _script(fake_llm, [[{
        "name": "generate_shot_image",
        "args": {"shot_id": shot["id"], "workflow_id": wf["id"], "seed": 4},
    }]])
    r = await client.post(f"/api/projects/{p['id']}/chat", json={"text": "这一镜强制用强制款出一张"})
    assert _parse_sse(r.text)[-1][0] == "done"

    result = _tool_result(fake_llm)
    assert result["template"] == "强制款"
    assert set(result["expected"]) == {"characters", "image_desc", "image_prompt_en"}

    assets = (await client.get(f"/api/projects/{p['id']}/assets?kind=shot")).json()["assets"]
    assert assets[0]["template_name"] == "强制款"
    # txt2img 没有放大节点，证明真的覆盖了自动选择
    assert all(n["class_type"] != "LatentUpscaleBy" for n in fake_comfy.submitted[-1].values())
