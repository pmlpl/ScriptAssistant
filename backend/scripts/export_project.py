"""把项目产出导出为 Markdown（对齐 output/P1 风格）。全异步，只读数据库。

运行：
  uv run python scripts/export_project.py --project 2 --out ../output/P2

导出三份文件：
  <项目名>-剧本v<N>.md   最新剧本全文
  <项目名>-分镜表.md      场景 + 镜头（带 P2 执行字段 / 场景资产）
  <项目名>-角色卡.md      角色画像 / 锚点串 / 正负向提示词（无角色时不生成）
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import SessionLocal, engine
from app.models.tables import Character, Project, Scene, ScriptVersion

FIELD_LABELS = [
    ("shot_size", "景别"),
    ("camera_move", "运镜"),
    ("duration_sec", "时长"),
    ("transition", "转场"),
    ("sfx", "音效"),
]


def _safe_name(name: str) -> str:
    return "".join(c for c in name if c not in '\\/:*?"<>|').strip()


async def _latest_script(db: AsyncSession, project_id: int) -> ScriptVersion | None:
    return await db.scalar(
        select(ScriptVersion)
        .where(ScriptVersion.project_id == project_id)
        .order_by(ScriptVersion.version.desc())
        .limit(1)
    )


async def _scenes(db: AsyncSession, project_id: int) -> list[Scene]:
    result = await db.execute(
        select(Scene)
        .where(Scene.project_id == project_id)
        .options(selectinload(Scene.shots))
        .order_by(Scene.seq)
    )
    return list(result.scalars().all())


async def _characters(db: AsyncSession, project_id: int) -> list[Character]:
    result = await db.execute(
        select(Character).where(Character.project_id == project_id).order_by(Character.id)
    )
    return list(result.scalars().all())


def _model_note(model: str) -> str:
    return f" | 生成模型 {model}" if model else ""


def _render_script(project: Project, sv: ScriptVersion, model: str = "") -> str:
    header = (
        f"# {project.name} · 剧本 v{sv.version}\n\n"
        f"> 项目 {project.id} | 剧本版本 v{sv.version} | 灵感原文见项目记录{_model_note(model)}\n\n"
    )
    return header + sv.content.rstrip() + "\n"


def _render_storyboard(project: Project, sv: ScriptVersion, scenes: list[Scene], model: str = "") -> str:
    shot_count = sum(len(s.shots) for s in scenes)
    lines = [
        f"# {project.name} 分镜表\n",
        f"> 项目 {project.id} | 剧本版本 v{sv.version if sv else '?'} | "
        f"{len(scenes)} 场景 {shot_count} 镜 | 含 P2 执行字段{_model_note(model)}\n",
    ]
    for scene in scenes:
        lines += [f"## 场景 {scene.seq} · {scene.title}\n"]
        if scene.summary:
            lines += [scene.summary, ""]
        if scene.visual_prompt:
            lines += [f"**场景资产提示词（环境锚点，出图时原样复用）**：{scene.visual_prompt}", ""]
        lines += ["| 镜 | 画面描述 | 台词/旁白 | 情绪 | 景别 | 运镜 | 时长 | 转场 | 音效 | 状态 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for sh in scene.shots:
            # 旧项目（P1 时代产出）没有 P2 执行字段，值为 None：按空串渲染
            def cell(v) -> str:
                return "" if v is None else str(v).replace("|", "\\|").replace("\n", " ")

            cells = [
                cell(sh.seq),
                cell(sh.image_desc),
                cell(sh.dialogue),
                cell(sh.emotion),
                cell(sh.shot_size),
                cell(sh.camera_move),
                cell(sh.duration_sec),
                cell(sh.transition),
                cell(sh.sfx),
                cell(sh.status),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def _props_text(props) -> str:
    if not props:
        return "（无）"
    return "、".join(str(p) for p in props)


def _render_characters(project: Project, chars: list[Character], model: str = "") -> str:
    lines = [
        f"# {project.name} 角色卡\n",
        f"> 项目 {project.id} | {len(chars)} 位角色 | 锚点串出图时原样复用、不改写{_model_note(model)}\n",
    ]
    for c in chars:
        lines += [f"## {c.name}\n"]
        if c.bio:
            lines += [f"**详细画像**：{c.bio}", ""]
        if c.anchor:
            lines += [f"**锚点串（原样复用）**：{c.anchor}", ""]
        lines += [f"**随身道具**：{_props_text(c.props)}", ""]
        if c.appearance_prompt:
            lines += [f"**形象提示词（正向）**：\n\n```\n{c.appearance_prompt}\n```\n"]
        if c.negative_prompt:
            lines += [f"**形象提示词（负向）**：\n\n```\n{c.negative_prompt}\n```\n"]
        lines.append("---\n")
    return "\n".join(lines)


def _display_name(project: Project, override: str | None) -> str:
    """文件标题用输出名（--name），与 output/P1 的命名对齐。"""
    return override or project.name


async def main() -> None:
    parser = argparse.ArgumentParser(description="导出项目产出 Markdown")
    parser.add_argument("--project", required=True, help="项目 id 或项目名")
    parser.add_argument("--out", default="../output/P2", help="输出目录")
    parser.add_argument("--name", help="输出文件名前缀（默认用项目名，可传 '远城合租' 与 P1 对齐）")
    parser.add_argument("--model", help="标注生成模型（文件名后缀；默认读 .env 的 LLM_MODEL）")
    args = parser.parse_args()

    model = args.model
    if not model:
        from dotenv import dotenv_values  # 延迟导入：无 .env 时也能用 --model 显式指定
        model = dotenv_values(Path(__file__).resolve().parent / ".env").get("LLM_MODEL", "unknown")
    suffix = _safe_name(model)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    async with SessionLocal() as db:
        if args.project.isdigit():
            project = await db.get(Project, int(args.project))
        else:
            project = await db.scalar(select(Project).where(Project.name == args.project))
        if project is None:
            print(f"项目不存在: {args.project}")
            return

        sv = await _latest_script(db, project.id)
        scenes = await _scenes(db, project.id)
        chars = await _characters(db, project.id)
        display = _display_name(project, args.name)
        base = _safe_name(display)
        # 渲染时用展示名替换标题里的库名
        view = Project(id=project.id, name=display, idea=project.idea,
                       style_config=project.style_config, status=project.status)

        written: list[Path] = []
        if sv:
            p = out_dir / f"{base}-剧本v{sv.version}-{suffix}.md"
            p.write_text(_render_script(view, sv, model), encoding="utf-8")
            written.append(p)
        if scenes:
            p = out_dir / f"{base}-分镜表-{suffix}.md"
            p.write_text(_render_storyboard(view, sv, scenes, model), encoding="utf-8")
            written.append(p)
        if chars:
            p = out_dir / f"{base}-角色卡-{suffix}.md"
            p.write_text(_render_characters(view, chars, model), encoding="utf-8")
            written.append(p)

    print(f"项目 {project.id}「{project.name}」导出完成：")
    for p in written:
        print(f"  {p.resolve()}  ({p.stat().st_size} bytes)")
    if not chars:
        print("  提示：该项目暂无角色数据，角色卡未生成（需先跑 extract → clarify → prompt）")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
