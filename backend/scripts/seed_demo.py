"""把仓库内置的样例项目导入数据库（零 LLM 调用、零真实出图）。

默认导入到**独立库** script_assistant_demo —— 不碰 .env 里配置的业务库：

    cd backend
    uv run python scripts/seed_demo.py

可选参数：
    --into-current   导入到 .env 里配置的库（而不是独立 demo 库）
    --reset          目标库里已有同名样例项目时先删干净再导

样例数据来自 backend/seed/demo_project.json（抽自真实运行的一号项目，已脱敏）：
项目 + 5 版剧本 + 12 场景 + 48 分镜 + 7 角色卡 + 46 资产 + 13 次澄清会话
+ 193 条对话日志 + 8 份出图工作流。图片在 backend/data/assets/demo/（等比缩小版）。

导入后用这个 DATABASE_URL 启动后端即可看到样例项目：
    mysql+asyncmy://root:123456@127.0.0.1:3306/script_assistant_demo?charset=utf8mb4
"""
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.models.tables import (
    Asset,
    Base,
    Character,
    ChatMessage,
    ClarifySession,
    Project,
    Scene,
    ScriptVersion,
    Shot,
    Workflow,
)

SEED_FILE = Path(__file__).resolve().parent.parent / "seed" / "demo_project.json"
DEMO_DB = "script_assistant_demo"


def _dt(value):
    if isinstance(value, str) and value:
        return datetime.fromisoformat(value)
    return value


def _target_url(into_current: bool) -> str:
    url = settings.database_url
    if into_current:
        return url
    marker = "/script_assistant"
    if marker in url:
        return url.replace(marker, "/" + DEMO_DB, 1)
    return url.rsplit("/", 1)[0] + "/" + DEMO_DB


def _db_name_of(db_url: str) -> str:
    return db_url.split("://", 1)[1].split("/", 1)[1].split("?", 1)[0]


async def _ensure_db(db_url: str) -> None:
    """库不存在就建（utf8mb4，和 init_db.py 一致）。"""
    db_name = _db_name_of(db_url)
    server_url = db_url.replace("/" + db_name, "/", 1)
    engine = create_async_engine(server_url, pool_pre_ping=True)
    async with engine.begin() as conn:
        rows = (
            await conn.execute(
                text("SHOW DATABASES LIKE :n"), {"n": db_name}
            )
        ).scalars().all()
        if not rows:
            await conn.execute(
                text(
                    f"CREATE DATABASE `{db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
    await engine.dispose()


async def _clear_demo(session, name: str) -> None:
    """删掉已有的同名样例项目及其子表（外键安全的顺序）。"""
    pid = (
        await session.execute(
            select(Project.id).where(Project.name == name).limit(1)
        )
    ).scalar_one_or_none()
    if pid is None:
        return
    scene_ids = select(Scene.id).where(Scene.project_id == pid)
    await session.execute(delete(Shot).where(Shot.scene_id.in_(scene_ids)))
    await session.execute(delete(Scene).where(Scene.project_id == pid))
    await session.execute(delete(ScriptVersion).where(ScriptVersion.project_id == pid))
    await session.execute(delete(Character).where(Character.project_id == pid))
    await session.execute(delete(Asset).where(Asset.project_id == pid))
    await session.execute(delete(ClarifySession).where(ClarifySession.project_id == pid))
    await session.execute(delete(ChatMessage).where(ChatMessage.project_id == pid))
    await session.execute(delete(Workflow).where(Workflow.project_id == pid))
    await session.execute(delete(Project).where(Project.id == pid))
    print(f"已清掉旧样例项目 id={pid}")


async def _wipe_demo_db(session) -> None:
    """demo 库是脚本自己的专用库：--reset 时整库清空，避免残留旧版本样例。"""
    for model in (
        Shot,
        Scene,
        ScriptVersion,
        Character,
        Asset,
        ClarifySession,
        ChatMessage,
        Workflow,
        Project,
    ):
        await session.execute(delete(model))
    print("已清空 demo 库全部表")


async def main() -> None:
    into_current = "--into-current" in sys.argv
    reset = "--reset" in sys.argv

    seed = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    demo_name = seed["project"]["name"]

    db_url = _target_url(into_current)
    db_name = _db_name_of(db_url)
    print(f"目标库：{db_name}")
    print(f"数据源：{SEED_FILE}")

    await _ensure_db(db_url)
    engine = create_async_engine(db_url, pool_pre_ping=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        async with session.begin():
            if reset:
                if db_name == DEMO_DB:
                    # demo 库是本脚本专用库，整库清空最干净（也清掉旧版本样例的残留）
                    await _wipe_demo_db(session)
                else:
                    await _clear_demo(session, demo_name)
            else:
                exists = (
                    await session.execute(
                        select(Project.id).where(Project.name == demo_name).limit(1)
                    )
                ).scalar_one_or_none()
                if exists is not None:
                    print(f"目标库里已有同名样例项目（id={exists}），跳过。加 --reset 可重导。")
                    await engine.dispose()
                    return

        async with session.begin():
            # 1) 项目
            p = seed["project"]
            project = Project(
                name=p["name"],
                idea=p["idea"],
                style_config=p["style_config"],
                status=p["status"],
                created_at=_dt(p["created_at"]),
                updated_at=_dt(p["updated_at"]),
            )
            session.add(project)
            await session.flush()
            pid = project.id

            # 2) 剧本版本
            for r in seed["script_versions"]:
                session.add(
                    ScriptVersion(
                        project_id=pid,
                        version=r["version"],
                        content=r["content"],
                        created_at=_dt(r["created_at"]),
                    )
                )

            # 3) 场景 + 4) 分镜
            scene_map = {}
            shot_map = {}
            for r in seed["scenes"]:
                s = Scene(
                    project_id=pid,
                    seq=r["seq"],
                    title=r["title"],
                    summary=r["summary"],
                    visual_prompt=r["visual_prompt"],
                )
                session.add(s)
                await session.flush()
                scene_map[r["old_id"]] = s.id

            for r in seed["shots"]:
                s = Shot(
                    scene_id=scene_map[r["old_scene_id"]],
                    seq=r["seq"],
                    image_desc=r["image_desc"],
                    dialogue=r["dialogue"],
                    emotion=r["emotion"],
                    prompt=r["prompt"],
                    status=r["status"],
                    shot_size=r["shot_size"],
                    camera_move=r["camera_move"],
                    duration_sec=r["duration_sec"],
                    transition=r["transition"],
                    sfx=r["sfx"],
                    image_prompt_en=r["image_prompt_en"],
                )
                session.add(s)
                await session.flush()
                shot_map[r["old_id"]] = s.id

            # 5) 角色卡（先不挂资产，等资产插完再回填，打破 assets<->characters 循环依赖）
            char_map = {}
            char_objs = {}
            for r in seed["characters"]:
                c = Character(
                    project_id=pid,
                    name=r["name"],
                    bio=r["bio"],
                    appearance_prompt=r["appearance_prompt"],
                    anchor=r["anchor"],
                    props=r["props"],
                    negative_prompt=r["negative_prompt"],
                )
                session.add(c)
                await session.flush()
                char_map[r["old_id"]] = c.id
                char_objs[r["old_id"]] = c

            # 6) 资产（ref_id 指向角色 id 或分镜 id）
            asset_map = {}
            for r in seed["assets"]:
                a = Asset(
                    project_id=pid,
                    kind=r["kind"],
                    ref_id=char_map.get(r["ref_old_id"]) if r["kind"] == "character"
                    else shot_map.get(r["ref_old_id"]),
                    file_path=r["file_path"],
                    prompt=r["prompt"],
                    seed=r["seed"],
                    created_at=_dt(r["created_at"]),
                    negative_prompt=r["negative_prompt"],
                    template_name=r["template_name"],
                    meta=r["meta"],
                )
                session.add(a)
                await session.flush()
                asset_map[r["old_id"]] = a.id

            # 7) 回填角色卡的基准图 / 立绘引用
            for r in seed["characters"]:
                c = char_objs[r["old_id"]]
                if r["ref_asset_old_id"] is not None:
                    c.ref_asset_id = asset_map.get(r["ref_asset_old_id"])
                if r["portrait_asset_old_id"] is not None:
                    c.portrait_asset_id = asset_map.get(r["portrait_asset_old_id"])

            # 8) 澄清会话 + 9) 对话日志
            for r in seed["clarify_sessions"]:
                session.add(
                    ClarifySession(
                        project_id=pid, topic=r["topic"], qa=r["qa"], status=r["status"]
                    )
                )
            for r in seed["chat_messages"]:
                session.add(
                    ChatMessage(
                        project_id=pid,
                        role=r["role"],
                        kind=r["kind"],
                        text=r["text"],
                        meta=r["meta"],
                        created_at=_dt(r["created_at"]),
                    )
                )

            # 10) 出图工作流（global 的 project_id 保持 NULL）
            for r in seed["workflows"]:
                session.add(
                    Workflow(
                        project_id=None if r["is_global"] else pid,
                        name=r["name"],
                        kind=r["kind"],
                        mode=r["mode"],
                        spec=r["spec"],
                        graph=r["graph"],
                        default_negative=r["default_negative"],
                        status=r["status"],
                        source=r["source"],
                        version=r["version"],
                        sample_file=r["sample_file"],
                    )
                )

    await engine.dispose()

    print()
    print("样例项目导入完成：")
    print(f"  项目      1（{demo_name}）")
    print(f"  剧本      {len(seed['script_versions'])} 版")
    print(f"  场景      {len(seed['scenes'])}")
    print(f"  分镜      {len(seed['shots'])}")
    print(f"  角色卡    {len(seed['characters'])}")
    print(f"  资产      {len(seed['assets'])}（图片在 backend/data/assets/demo/）")
    print(f"  澄清会话  {len(seed['clarify_sessions'])}")
    print(f"  对话日志  {len(seed['chat_messages'])}")
    print(f"  工作流    {len(seed['workflows'])}")
    print()
    print("用下面的 DATABASE_URL 启动后端即可浏览样例：")
    print(f"  DATABASE_URL={db_url}")
    print("（或把 .env 的 DATABASE_URL 改成上面这行）")


asyncio.run(main())
