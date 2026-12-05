"""P13：创作侧的手（改剧本/加场次/改角色卡/比版本）+ 出图文本让位参考图。"""
import json

import pytest

from app.models.tables import Character, Project, Scene, ScriptVersion
from app.services.chat_tools import execute_tool
from app.services.prompt_factory import build_shot_image_prompt, strip_hair
from tests.conftest import FakeLLM

# ---------- 出图：有 portrait 时文本剥掉发色发型 ----------


class _Char:
    def __init__(self, cid, appearance, negative="", name="角色"):
        self.id = cid
        self.appearance_prompt = appearance
        self.negative_prompt = negative
        self.name = name


class _Shot:
    image_prompt_en = "two people, apartment corridor, night, warm light"


class _Project:
    id = 1
    name = "P13"
    idea = ""
    style_config = None


def test_strip_hair_drops_colour_and_style_but_keeps_face():
    out = strip_hair(
        "black shoulder-length wavy hair, oval face, pale cool skin, school uniform"
    )
    assert "hair" not in out
    for kept in ("oval face", "pale cool skin", "school uniform"):
        assert kept in out


def test_strip_hair_drops_style_words_without_the_word_hair():
    out = strip_hair("ponytail, sharp jawline, black blazer")
    assert "ponytail" not in out
    assert "sharp jawline" in out and "black blazer" in out


def test_shot_prompt_strips_hair_only_for_characters_with_portrait():
    locked = _Char(42, "1girl, black shoulder-length wavy hair, pale skin, cream knit sweater")
    free = _Char(43, "1boy, short black hair, pale skin, white shirt")
    prompts = build_shot_image_prompt(_Shot(), _Project(), [locked, free], ref_ids={42})

    # 锁了参考图的角色：发色/发型交给参考图，文本只留脸和衣服
    assert "black shoulder-length wavy hair" not in prompts["prompt"]
    assert "pale skin" in prompts["prompt"] and "cream knit sweater" in prompts["prompt"]
    # 没有参考图的角色：文本照旧（它是唯一的外貌来源）
    assert "short black hair" in prompts["prompt"]


def test_shot_prompt_unchanged_when_no_portrait():
    char = _Char(44, "1girl, long red hair, pale skin")
    prompts = build_shot_image_prompt(_Shot(), _Project(), [char])
    assert "long red hair" in prompts["prompt"]


# ---------- 创作工具：直接写库 ----------


@pytest.fixture()
async def project_row(db_session_factory):
    async with db_session_factory() as db:
        project = Project(name="P13", idea="合租")
        db.add(project)
        await db.commit()
        await db.refresh(project)
        return project


async def test_add_scene_appends_with_shots(db_session_factory, project_row):
    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        raw = await execute_tool(
            db, project, "add_scene",
            {
                "title": "房东上门催租",
                "summary": "房东堵在门口要钱，男主第一次见到邻居",
                "shots": [
                    {"image_desc": "门口对峙，房东叉腰", "dialogue": "这个月房租呢？",
                     "shot_size": "中景", "camera_move": "固定"},
                    {"image_desc": "男主低头翻钱包", "emotion": "窘迫", "duration_sec": 3},
                ],
            },
        )
        payload = json.loads(raw)
        assert payload["seq"] == 1 and payload["shot_count"] == 2
        assert payload["shots"][0]["seq"] == 1

    async with db_session_factory() as db:
        scenes = (await db.execute(Scene.__table__.select())).all()
        assert len(scenes) == 1 and scenes[0].title == "房东上门催租"


async def test_add_scene_inserts_at_position_and_shifts(db_session_factory, project_row):
    async with db_session_factory() as db:
        db.add(Scene(project_id=project_row.id, seq=1, title="第一场", summary=""))
        db.add(Scene(project_id=project_row.id, seq=2, title="第二场", summary=""))
        await db.commit()

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        raw = await execute_tool(
            db, project, "add_scene",
            {"title": "插在中间", "position": 2, "shots": [{"image_desc": "雨夜街道"}]},
        )
        assert json.loads(raw)["seq"] == 2

    async with db_session_factory() as db:
        rows = (await db.execute(Scene.__table__.select().order_by(Scene.seq))).all()
        assert [r.title for r in rows] == ["第一场", "插在中间", "第二场"]
        assert [r.seq for r in rows] == [1, 2, 3]


async def test_add_scene_requires_shots(db_session_factory, project_row):
    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        raw = await execute_tool(db, project, "add_scene", {"title": "空场景", "shots": []})
        assert "error" in json.loads(raw)


async def test_update_character_bio_rejects_pure_chinese_appearance(
    db_session_factory, project_row
):
    async with db_session_factory() as db:
        char = Character(project_id=project_row.id, name="林川", bio="", appearance_prompt="")
        db.add(char)
        await db.commit()
        char_id = char.id

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        raw = await execute_tool(
            db, project, "update_character_bio",
            {"name": "林川", "appearance_prompt": "黑色短发，白衬衫"},
        )
        assert "英文 tag" in json.loads(raw)["error"]

        raw = await execute_tool(
            db, project, "update_character_bio",
            {"name": "林川", "bio": "刚毕业，来陌生城市找工作",
             "appearance_prompt": "黑色短发，白衬衫\nshort black hair, white shirt"},
        )
        payload = json.loads(raw)
        assert payload["character_id"] == char_id
        assert {c["field"] for c in payload["changed"]} == {"bio", "appearance_prompt"}


async def test_compare_versions_reports_diff(db_session_factory, project_row):
    async with db_session_factory() as db:
        db.add(ScriptVersion(project_id=project_row.id, version=1,
                             content="# 剧本\n\n起：男生找房。\n承：合租。"))
        db.add(ScriptVersion(project_id=project_row.id, version=2,
                             content="# 剧本\n\n起：男生在雨夜找房。\n承：合租。\n转：冲突。"))
        await db.commit()

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        payload = json.loads(await execute_tool(db, project, "compare_versions", {}))
        assert payload["a"]["version"] == 1 and payload["b"]["version"] == 2
        assert payload["stats"]["added_lines"] == 2
        assert "雨夜" in payload["diff"]


async def test_compare_versions_needs_two_versions(db_session_factory, project_row):
    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        payload = json.loads(await execute_tool(db, project, "compare_versions", {}))
        assert "error" in payload


async def test_revise_script_saves_new_version_and_marks_storyboard_stale(
    db_session_factory, project_row
):
    async with db_session_factory() as db:
        db.add(ScriptVersion(project_id=project_row.id, version=1, content="# 旧剧本"))
        await db.commit()

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        llm = FakeLLM()
        payload = json.loads(
            await execute_tool(
                db, project, "revise_script",
                {"requirement": "第二场改成雨夜"}, llm=llm,
            )
        )
        assert payload["version"] == 2 and payload["base_version"] == 1
        assert payload["stale_storyboard"] is True
        # 上一版全文与修改要求都进了 prompt
        assert "旧剧本" in llm.stream_calls[0]["user"]
        assert "第二场改成雨夜" in llm.stream_calls[0]["user"]

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        assert project.status == "draft"


async def test_revise_script_without_version_fails_cleanly(db_session_factory, project_row):
    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        payload = json.loads(
            await execute_tool(
                db, project, "revise_script", {"requirement": "改一下"}, llm=FakeLLM()
            )
        )
        assert "error" in payload


# ---------- portrait 提示词卫生：背景/姿态/画风词不能进参考图 ----------


def test_strip_tags_matches_compound_tags():
    """复合词条也要命中：角色卡写的是 "full body character sheet"，剥离集合里是拆开的两项。"""
    from app.services.prompt_factory import _PORTRAIT_DROP, _strip_tags

    out = _strip_tags("full body character sheet, oval face, burgundy cardigan", _PORTRAIT_DROP)
    assert "full body" not in out and "character sheet" not in out
    assert "oval face" in out and "burgundy cardigan" in out


def test_portrait_prompt_drops_background_pose_and_style_noise():
    """乘务员/表姐的真实词条：带背景、光、姿态、画风——这些进了参考图就会变成小剧照。"""
    from app.services.prompt_factory import build_character_image_prompt

    char = _Char(
        47,
        "anime style, 25 year old female train attendant, round face, almond eyes, "
        "navy high-speed rail uniform, blurred train seats and window background, "
        "slight forward lean, half body portrait, soft overhead cabin light",
    )
    prompt = build_character_image_prompt(char, _Project(), portrait=True)["prompt"]
    for bad in ("seats", "forward", "cabin", "half body", "blurred"):
        assert bad not in prompt
    # 身份与服装必须留下（否则参考图就不是这个人了）
    assert "round face" in prompt and "navy high-speed rail uniform" in prompt
    # 构图由 PORTRAIT_TAGS 统一控制
    assert "headshot" in prompt and "plain solid background" in prompt


# ---------- P13.2：角色卡里的构图词不能进镜头提示词 ----------


def test_shot_prompt_drops_character_composition_tags():
    """镜头写 "wide shot"、角色块又写 "full body, standing"，两个构图指令打架。"""
    from app.services.prompt_factory import build_shot_image_prompt

    char = _Char(
        50,
        "1girl, full body, standing, character sheet, white background, "
        "oval face, red wool coat",
    )
    prompt = build_shot_image_prompt(_Shot(), _Project(), [char])["prompt"]
    for bad in ("full body", "standing", "character sheet", "white background"):
        assert bad not in prompt
    assert "oval face" in prompt and "red wool coat" in prompt


def test_strip_composition_keeps_people_and_identity_tags():
    from app.services.prompt_factory import strip_composition

    out = strip_composition("2people, 1girl, 1boy, full body, pale skin, navy uniform")
    assert "2people" in out and "1girl" in out and "1boy" in out
    assert "pale skin" in out and "navy uniform" in out
    assert "full body" not in out


async def test_update_character_bio_warns_when_card_contains_composition(
    db_session_factory, project_row
):
    """角色卡写构图词要提醒（不拒绝：存量数据本来就这么写的）。"""
    async with db_session_factory() as db:
        db.add(Character(project_id=project_row.id, name="林川", bio="", appearance_prompt=""))
        await db.commit()

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        payload = json.loads(
            await execute_tool(
                db, project, "update_character_bio",
                {
                    "name": "林川",
                    "appearance_prompt": "short black hair, white shirt, "
                                         "head and shoulders portrait, plain pure white background",
                },
            )
        )
        assert "warning" in payload and "构图词" in payload["warning"]


async def test_update_character_bio_warns_when_card_contains_composition(
    db_session_factory, project_row
):
    """角色卡写构图词要提醒（不拒绝：存量数据本来就这么写的）。"""
    async with db_session_factory() as db:
        db.add(Character(project_id=project_row.id, name="林川", bio="", appearance_prompt=""))
        await db.commit()

    async with db_session_factory() as db:
        project = await db.get(Project, project_row.id)
        payload = json.loads(
            await execute_tool(
                db, project, "update_character_bio",
                {
                    "name": "林川",
                    "appearance_prompt": "short black hair, white shirt, "
                                         "head and shoulders portrait, plain pure white background",
                },
            )
        )
        assert "warning" in payload and "构图词" in payload["warning"]
