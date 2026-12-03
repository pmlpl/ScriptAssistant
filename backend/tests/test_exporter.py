"""P4 导出层测试：占位图 / 文件名安全化 / 409 语义 / 完整导出包 / 选图规则。全程零成本。"""
import io
import json
import zipfile

import pytest

from app.services.exporter import placeholder_png, safe_name
from tests.fakes import PNG_1X1
from tests.test_generate import _parse_sse


# ---- 纯函数 ----
def test_placeholder_png_is_valid_gray():
    raw = placeholder_png()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    # IHDR：宽 1 / 高 1 / 8bit / RGB(2) —— 与 FakeComfy 的 RGBA 透明图可区分
    ihdr = raw[16:29]
    assert ihdr[:8] == (1).to_bytes(4, "big") + (1).to_bytes(4, "big")
    assert ihdr[8:] == bytes([8, 2, 0, 0, 0])
    # IDAT 解压后 = filter(0) + 灰像素
    pos, idat = 8, None
    while pos < len(raw):
        ln = int.from_bytes(raw[pos:pos + 4], "big")
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + ln]
        if tag == b"IDAT":
            idat = data
        pos += 12 + ln
    import zlib
    assert zlib.decompress(idat) == b"\x00\x88\x88\x88"


def test_safe_name_strips_illegal_and_falls_back():
    assert safe_name("林川") == "林川"
    assert safe_name("a/b:c*d") == "a_b_c_d"
    assert safe_name('  x"y<z> ') == "x_y_z_"  # 首尾空白被 strip，" 与 < > 各换成一个 _
    assert safe_name("???") == "unnamed"


# ---- 409 语义 ----
@pytest.mark.asyncio
async def test_export_409_without_script(client, make_project):
    p = await make_project()
    r = await client.post(f"/api/projects/{p['id']}/export")
    assert r.status_code == 409
    assert "expand" in r.json()["detail"]


@pytest.mark.asyncio
async def test_export_409_without_split(client, make_project):
    p = await make_project()
    await client.post(f"/api/projects/{p['id']}/expand", json={})
    r = await client.post(f"/api/projects/{p['id']}/export")
    assert r.status_code == 409
    assert "split" in r.json()["detail"]


# ---- 完整导出包 ----
async def _project_fully_prepared(client, fake_comfy, seeded_templates):
    """建项目 → expand → split → extract → 角色 prompt+出图 → 第一个镜头出图。
    FakeLLM 固定数据：2 场景 3 镜；返回 (project, scenes, shots, chars)。"""
    p = (await client.post("/api/projects", json={"name": "远城合租", "idea": "一个合租故事"})).json()
    await client.post(f"/api/projects/{p['id']}/expand", json={})
    split_resp = await client.post(f"/api/projects/{p['id']}/split", json={})
    sb = _parse_sse(split_resp.text)[-1][1]  # P4：split 为 SSE，取 done.data
    shots = [s for sc in sb["scenes"] for s in sc["shots"]]
    chars = (await client.post(f"/api/projects/{p['id']}/characters/extract", json={})).json()["characters"]

    seeded_templates()
    await client.post(f"/api/characters/{chars[0]['id']}/prompt", json={})
    r1 = await client.post(f"/api/characters/{chars[0]['id']}/generate", json={"seed": 42})
    assert r1.status_code == 200, r1.text
    r2 = await client.post(f"/api/shots/{shots[0]['id']}/generate", json={"seed": 7})
    assert r2.status_code == 200, r2.text
    return p, sb, shots, chars


@pytest.mark.asyncio
async def test_export_full_package(client, make_project, seeded_templates, fake_comfy):
    p, sb, shots, chars = await _project_fully_prepared(client, fake_comfy, seeded_templates)

    r = await client.post(f"/api/projects/{p['id']}/export")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"]
    assert "UTF-8''" in r.headers["content-disposition"]

    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(zf.namelist())
    # 骨架文件齐全
    assert {"script.md", "storyboard.md", "report.json"} <= names
    assert f"shots/S01_01.png" in names and f"shots/S01_02.png" in names and f"shots/S02_01.png" in names
    # 选图规则：出过图的镜头 = FakeComfy 字节；未出图 = 灰色占位
    assert zf.read("shots/S01_01.png") == PNG_1X1
    assert zf.read("shots/S01_02.png") == placeholder_png()
    assert zf.read("shots/S02_01.png") == placeholder_png()
    # 剧本与分镜表内容
    assert "合租" in zf.read("script.md").decode("utf-8")
    sb_md = zf.read("storyboard.md").decode("utf-8")
    assert "初到陌生城" in sb_md and "S01_02" in sb_md
    assert "占位（未出图）" in sb_md
    # 角色基准图进包（chars[0] 出过图）；另一角色无基准图 → missing 列表
    assert any(n.startswith("characters/") for n in names)
    report = json.loads(zf.read("report.json"))
    assert report["shot_total"] == 3
    assert report["shot_with_image"] == 1
    assert report["shot_placeholder"] == 2
    assert report["placeholder_list"] == ["S01_02", "S02_01"]
    assert len(report["characters"]) == 2
    assert report["characters"][0]["ref"] is True
    assert len(report["missing_ref_characters"]) == 1

    # 导出后项目状态置 exported
    projects = (await client.get("/api/projects")).json()
    assert next(x for x in projects if x["id"] == p["id"])["status"] == "exported"


@pytest.mark.asyncio
async def test_export_picks_latest_asset(client, make_project, seeded_templates, fake_comfy):
    """重抽历史取最新一张：第二次出图后 storyboard.md 的 asset id 应是较大者。"""
    p, sb, shots, chars = await _project_fully_prepared(client, fake_comfy, seeded_templates)
    r2 = await client.post(f"/api/shots/{shots[0]['id']}/generate", json={"seed": 999})
    assert r2.status_code == 200
    latest_id = r2.json()["id"]

    r = await client.post(f"/api/projects/{p['id']}/export")
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    sb_md = zf.read("storyboard.md").decode("utf-8")
    assert f"✅（asset {latest_id}）" in sb_md
    report = json.loads(zf.read("report.json"))
    assert report["shot_with_image"] == 1  # 同一镜头两张图，导出只算一张


@pytest.mark.asyncio
async def test_export_404_unknown_project(client):
    r = await client.post("/api/projects/9999/export")
    assert r.status_code == 404
