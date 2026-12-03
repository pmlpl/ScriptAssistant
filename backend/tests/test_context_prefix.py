"""P2 收尾：统一共享缓存前缀（跨端点一致、变化内容不掺入）。

DeepSeek 硬盘缓存从第 0 个 token 算前缀，前缀里只要掺进角色名/qa/任务指令，
四个端点就会各自分叉、命中率归零。这里同时锁住「内容」和「调用点」。
"""
import importlib.util
import json
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.models.tables import Project, ScriptVersion
from app.services.context_prefix import STYLE_PLACEHOLDER, build_shared_prefix


async def test_build_shared_prefix_uses_latest_script_and_style_anchor(db_engine):
    """前缀只含最新剧本全文 + 画风锚点串；取最新版本，不带旧版本。"""
    Session = async_sessionmaker(db_engine, expire_on_commit=False)
    async with Session() as db:
        p = Project(
            name="远城合租",
            idea="一个合租故事",
            style_config={"style_anchor": "日系赛璐璐，柔和自然光"},
        )
        db.add(p)
        await db.flush()
        db.add(ScriptVersion(project_id=p.id, version=1, content="剧本正文-甲"))
        db.add(ScriptVersion(project_id=p.id, version=2, content="剧本正文-乙"))
        await db.commit()

        prefix = await build_shared_prefix(db, p)
        assert "【项目剧本全文】" in prefix
        assert "剧本正文-乙" in prefix
        assert "剧本正文-甲" not in prefix
        assert "日系赛璐璐，柔和自然光" in prefix

        # 未设定画风时退化为固定占位，保证前缀仍可复用
        p.style_config = {}
        prefix2 = await build_shared_prefix(db, p)
        assert STYLE_PLACEHOLDER in prefix2
        assert "剧本正文-乙" in prefix2


async def test_style_suffix_key_is_accepted_as_fallback(db_engine):
    """P3：早期项目用 style_suffix 键，不能退化成 dict 字符串。"""
    Session = async_sessionmaker(db_engine, expire_on_commit=False)
    async with Session() as db:
        p = Project(name="老项目", idea="x", style_config={"style_suffix": "日系漫剧"})
        db.add(p)
        await db.flush()
        prefix = await build_shared_prefix(db, p)
        assert prefix.rstrip().endswith("日系漫剧")
        assert "style_suffix" not in prefix


async def test_build_shared_prefix_without_script_does_not_fail(db_engine):
    """无剧本版本的项目（如纯问答）仍能构造前缀，不抛异常。"""
    Session = async_sessionmaker(db_engine, expire_on_commit=False)
    async with Session() as db:
        p = Project(name="空项目", idea="待扩写")
        db.add(p)
        await db.commit()
        prefix = await build_shared_prefix(db, p)
        assert "尚无剧本版本" in prefix
        assert STYLE_PLACEHOLDER in prefix


async def test_four_endpoints_share_one_identical_prefix(client, fake_llm, make_project):
    """split / extract / clarify / char prompt 四条链路必须用完全相同的 shared_prefix。"""
    p = await make_project()
    pid = p["id"]
    await client.post(f"/api/projects/{pid}/expand")  # 流式，不进 chat_json 记录
    await client.post(f"/api/projects/{pid}/split")
    chars = (await client.post(f"/api/projects/{pid}/characters/extract")).json()["characters"]
    char_id = chars[0]["id"]
    await client.post(
        f"/api/projects/{pid}/clarify", json={"topic": f"character:{char_id}"}
    )
    await client.post(f"/api/characters/{char_id}/prompt")

    calls = fake_llm.calls
    assert len(calls) == 4, f"预期 4 次结构化调用，实际 {len(calls)}"
    prefixes = [c["shared_prefix"] for c in calls]
    assert all(isinstance(x, str) and x for x in prefixes), "有端点没传共享前缀"
    assert len(set(prefixes)) == 1, "四个端点的前缀不一致，缓存会分叉"

    prefix = prefixes[0]
    assert "# 剧本：合租" in prefix  # FakeLLM 的固定剧本
    # 变化内容绝不能进前缀
    for forbidden in ("澄清主题", "角色名：", "已有问答", "请按上述剧本", "你是分镜师"):
        assert forbidden not in prefix, f"前缀掺入了变化内容：{forbidden}"
    # 变化内容应在 user 位
    assert any("角色名：" in c["user"] for c in calls)
    assert any("澄清主题" in c["user"] for c in calls)


def test_mock_llm_dispatch_ignores_shared_prefix():
    """mock 服务有两个 system（前缀 + 指令）时仍能按身份词正确分派。

    曾踩坑：_system() 只取第一条，加了共享前缀后所有端点都返回 split JSON。
    """
    path = Path(__file__).resolve().parents[1] / "scripts" / "mock_llm_server.py"
    spec = importlib.util.spec_from_file_location("mock_llm_server", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    prefix = "【项目剧本全文】\n# 剧本：合租\n【项目画风锚点串】\n日系赛璐璐"
    from app.services.llm_client import (
        SYSTEM_CLARIFY_CHAR,
        SYSTEM_EXTRACT_CHARS,
        SYSTEM_SPLIT,
    )

    def dispatch(system: str, user: str = "请输出 JSON") -> dict:
        req = mod.ChatRequest(
            model="mock",
            messages=[
                {"role": "system", "content": prefix},
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return json.loads(mod._json_content(mod._system(req), mod._user(req)))

    assert "scenes" in dispatch(SYSTEM_SPLIT)
    assert "characters" in dispatch(SYSTEM_EXTRACT_CHARS)
    assert "questions" in dispatch(SYSTEM_CLARIFY_CHAR)
    assert "questions" in dispatch(SYSTEM_CLARIFY_CHAR, "  A: 齐肩黑发")
