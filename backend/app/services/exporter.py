"""P4 导出编排：按分镜序打包漫剧包（图 + 剧本 + 分镜表 + 报告 + 视频化衔接三件套）→ zip。

选图规则：镜头取该 shot 最新一张 asset（id 最大，重抽历史取最新）；
角色取 ref_asset_id 基准图。未出图镜头写 1×1 灰 PNG 占位——文件序号连续，
供剪辑时间线（edit_plan.json）按文件名对位；占位清单写进 report.json 与 storyboard.md。
P5（2026-12-02）：zip 内新增 voice_script.md（配音脚本）/ edit_plan.json（剪辑时间线）/
subtitles.srt（字幕），全部由 shots 字段纯派生、零 LLM；图生视频 / TTS / BGM 的生成动作仍在边界外。
P14（2026-12-04）：再增 video_prompts.json（生视频平台素材包：逐镜首帧图 + 画面/运镜提示词），喂即梦/可灵。
zip 落系统临时目录，由路由层流式发送、发送完删除（不留盘，文件卫生）。
全异步（SQLAlchemy 2 async）：一次查询取齐数据，zip 构建为纯 CPU/磁盘。
"""
from __future__ import annotations

import json
import re
import struct
import tempfile
import zipfile
import zlib
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import BACKEND_DIR
from app.models.tables import Asset, Character, Project, Scene, ScriptVersion


def placeholder_png() -> bytes:
    """1×1 灰 PNG（RGB 136,136,136），struct+zlib 纯标准库生成，零新依赖。"""

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1 · 8bit · RGB
    idat = zlib.compress(b"\x00\x88\x88\x88")  # filter 0 + 灰色像素
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def safe_name(name: str) -> str:
    """文件名安全化（角色名/项目名可能含非法字符或空白）；清完不剩实体字符 → unnamed。"""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip())
    return "unnamed" if not cleaned or set(cleaned) <= {"_"} else cleaned


def shot_label(scene_seq: int, shot_seq: int) -> str:
    """分镜图文件名主干：S{场景:02d}_{镜头:02d}（>99 自动扩位）。"""
    return f"S{scene_seq:02d}_{shot_seq:02d}"


def _asset_bytes(asset: Asset) -> bytes | None:
    """读资产文件字节；路径空 / 文件不存在 → None（按占位处理并记入报告）。"""
    if not asset or not asset.file_path:
        return None
    p = BACKEND_DIR / asset.file_path
    if not p.is_file():
        return None
    return p.read_bytes()


async def collect(db: AsyncSession, project: Project) -> dict:
    """取导出所需全部数据（每次查询独立、全异步）。缺剧本/分镜 → LookupError → 路由层 409。"""
    sv = (
        await db.execute(
            select(ScriptVersion)
            .where(ScriptVersion.project_id == project.id)
            .order_by(ScriptVersion.version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if sv is None:
        raise LookupError("该项目还没有剧本版本：请先执行 expand")

    scenes = (
        await db.execute(
            select(Scene)
            .where(Scene.project_id == project.id)
            .options(selectinload(Scene.shots))
            .order_by(Scene.seq)
        )
    ).scalars().all()

    shots = [s for sc in scenes for s in sc.shots]
    if not shots:
        raise LookupError("该项目还没有分镜：请先执行 split")

    characters = (
        await db.execute(
            select(Character)
            .where(Character.project_id == project.id)
            .order_by(Character.id)
        )
    ).scalars().all()

    assets = (
        await db.execute(
            select(Asset)
            .where(Asset.project_id == project.id)
            .order_by(Asset.id.desc())
        )
    ).scalars().all()

    # id 降序遍历首见即最新（重抽历史取最新一张）
    latest_shot_asset: dict[int, Asset] = {}
    asset_by_id: dict[int, Asset] = {}
    for a in assets:
        asset_by_id[a.id] = a
        if a.kind == "shot" and a.ref_id is not None and a.ref_id not in latest_shot_asset:
            latest_shot_asset[a.ref_id] = a

    return {
        "script": sv,
        "scenes": list(scenes),
        "characters": list(characters),
        "latest_shot_asset": latest_shot_asset,
        "asset_by_id": asset_by_id,
    }


def storyboard_md(data: dict, project: Project, report: dict) -> str:
    """分镜表 md：每镜一小节（列表式，避免长文本破表格）。"""
    sv: ScriptVersion = data["script"]
    lines: list[str] = [
        f"# {project.name} 分镜表",
        "",
        f"> 剧本版本 v{sv.version} · 导出于 {datetime.now().isoformat(timespec='seconds')}",
        (
            f"> 共 {report['shot_total']} 镜 · 已出图 {report['shot_with_image']}"
            f" · 占位 {report['shot_placeholder']}"
        ),
        "",
    ]
    latest = data["latest_shot_asset"]
    for sc in data["scenes"]:
        lines.append(f"## S{sc.seq:02d} · {sc.title}")
        if sc.summary:
            lines.append("")
            lines.append(sc.summary)
        if sc.visual_prompt:
            lines.append("")
            lines.append(f"环境锚点：{sc.visual_prompt}")
        lines.append("")
        for shot in sc.shots:
            label = shot_label(sc.seq, shot.seq)
            exec_bits = [
                shot.shot_size, shot.camera_move,
                f"{shot.duration_sec}s" if shot.duration_sec else "",
                shot.transition,
                f"音效：{shot.sfx}" if shot.sfx else "",
            ]
            head = " / ".join(b for b in exec_bits if b)
            lines.append(f"### {label}" + (f" · {head}" if head else ""))
            lines.append(f"- 画面：{shot.image_desc}")
            if shot.dialogue:
                lines.append(f"- 台词：{shot.dialogue}")
            if shot.emotion:
                lines.append(f"- 情绪：{shot.emotion}")
            asset = latest.get(shot.id)
            if asset is not None:
                lines.append(f"- 出图：✅（asset {asset.id}）")
            else:
                lines.append("- 出图：⬜ 占位（未出图）")
            if shot.image_prompt_en:
                lines.append(f"- 提示词(en)：`{shot.image_prompt_en}`")
            lines.append("")
    return "\n".join(lines)


def _speak(line: str) -> tuple[str, str]:
    """「角色：台词」→ (角色, 台词)；无冒号前缀 → (旁白, 原文)。冒号前缀超过 12 字视为正文。"""
    m = re.match(r"^\s*([^：:\n]{1,12})\s*[：:]\s*(.+)$", line)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "旁白", line.strip()


def _cues(dialogue: str) -> list[tuple[str, str]]:
    """一条 dialogue 可能含多行台词，按行拆成 (角色, 台词)。"""
    return [c for c in (_speak(ln) for ln in (dialogue or "").splitlines() if ln.strip()) if c[1]]


# P14 素材包：运镜中文 → 给生视频平台的英文自然语言短句（按序匹配，首个命中即用）。
# 注意区分 摇（pan，原地转）/ 移（tracking，机位平移）/ 跟（follow），比 Wan 枚举更贴合平台语义。
_MOTION_PHRASES: list[tuple[str, str]] = [
    ("固定", "static camera"),
    ("静止", "static camera"),
    ("推", "slow push in"),
    ("拉", "slow pull back"),
    ("摇", "pan"),
    ("移", "tracking shot"),
    ("跟", "follow shot"),
    ("升", "crane up"),
    ("降", "crane down"),
    ("环", "orbiting move"),
]


def _motion_prompt(camera_move: str | None) -> str:
    """分镜表的运镜（中文）→ 给即梦/可灵这类图生视频平台的英文运镜短句。纯映射、零 LLM。"""
    text = (camera_move or "").strip()
    if not text:
        return "static camera"
    for key, phrase in _MOTION_PHRASES:
        if key in text:
            return phrase
    return "static camera"


# 素材包通用负面词：给生视频平台直接粘贴（画面瑕疵 / 变形 / 水印 / 多人肢体）。
_VIDEO_NEGATIVE = (
    "overexposed, low quality, worst quality, blurry, deformed, distorted body, "
    "extra limbs, text, watermark, logo"
)


def _timeline(data: dict) -> list[dict]:
    """按分镜序铺时间线（每镜 duration_sec，缺省 4s），每镜内多条台词均分时长。纯派生、零 LLM。"""
    t = 0.0
    rows: list[dict] = []
    idx = 0
    for sc in data["scenes"]:
        for shot in sc.shots:
            idx += 1
            dur = float(shot.duration_sec or 4)
            cues = _cues(shot.dialogue)
            step = dur / len(cues) if cues else 0.0
            cue_rows = []
            for i, (speaker, text) in enumerate(cues):
                cs, ce = round(t + i * step, 3), round(t + (i + 1) * step, 3)
                cue_rows.append({"speaker": speaker, "text": text, "start": cs, "end": ce})
            rows.append({
                "index": idx,
                "shot_id": shot.id,
                "label": shot_label(sc.seq, shot.seq),
                "file": f"shots/{shot_label(sc.seq, shot.seq)}.png",
                "scene_seq": sc.seq,
                "shot_seq": shot.seq,
                "start": round(t, 3),
                "end": round(t + dur, 3),
                "duration_sec": dur,
                "shot_size": shot.shot_size,
                "camera_move": shot.camera_move,
                "image_prompt_en": shot.image_prompt_en,
                "motion_prompt": _motion_prompt(shot.camera_move),
                "transition": shot.transition,
                "sfx": shot.sfx,
                "emotion": shot.emotion,
                "has_image": shot.id in data["latest_shot_asset"],
                "cues": cue_rows,
            })
            t += dur
    return rows


def voice_script_md(data: dict, project: Project) -> str:
    """配音脚本：按镜头序列「角色 × 台词 × 情绪 × 时间码」，喂 TTS。"""
    sv: ScriptVersion = data["script"]
    lines = [
        f"# {project.name} 配音脚本",
        "",
        f"> 剧本版本 v{sv.version} · 导出于 {datetime.now().isoformat(timespec='seconds')}",
        "",
    ]
    chars = data["characters"]
    if chars:
        lines.append("## 角色音色参考")
        for c in chars:
            lines.append(f"- **{c.name}**：{(c.bio or '').strip() or '（无小传）'}")
        lines.append("")
    lines.append("## 台词表")
    lines.append("")
    n = 0
    for sc in data["scenes"]:
        lines.append(f"### S{sc.seq:02d} · {sc.title}")
        for shot in sc.shots:
            for speaker, text in _cues(shot.dialogue):
                n += 1
                emo = f"（{shot.emotion}）" if shot.emotion else ""
                lines.append(
                    f"{n}. [{shot_label(sc.seq, shot.seq)}] **{speaker}**{emo}：{text}"
                )
        lines.append("")
    if n == 0:
        lines.append("（全片无台词）")
    return "\n".join(lines)


def edit_plan_json(data: dict, project: Project) -> str:
    """剪辑时间线：镜头序 × 起止秒 × 转场 × 音效 × 台词 cue，喂 FFmpeg / 剪映草稿。"""
    sv: ScriptVersion = data["script"]
    rows = _timeline(data)
    plan = {
        "project": {"id": project.id, "name": project.name},
        "script_version": sv.version,
        "fps": 24,
        "total_duration_sec": rows[-1]["end"] if rows else 0.0,
        "shots": rows,
        "sfx": [
            {"at_sec": r["start"], "label": r["label"], "sfx": r["sfx"]}
            for r in rows if r["sfx"]
        ],
        "transitions": [
            {"at_sec": r["end"], "from": r["label"], "to": rows[i + 1]["label"], "type": r["transition"]}
            for i, r in enumerate(rows[:-1]) if r["transition"]
        ],
        "placeholders": [r["label"] for r in rows if not r["has_image"]],
    }
    return json.dumps(plan, ensure_ascii=False, indent=2)


def video_prompts_json(data: dict, project: Project) -> str:
    """P14 素材包：逐镜「首帧图 + 运镜/画面提示词 + 负面 + 时长 + 台词」，喂图生视频平台。

    **只列已出图的镜头**——平台图生视频吃首帧，1×1 灰占位喂进去只会出废片，
    缺图镜在这里跳过、在 report.json 的 placeholders 里留痕。纯派生、零 LLM。
    """
    sv: ScriptVersion = data["script"]
    rows = _timeline(data)
    items: list[dict] = []
    skipped: list[str] = []
    for r in rows:
        if not r["has_image"]:
            skipped.append(r["label"])
            continue
        img = (r.get("image_prompt_en") or "").strip()
        motion = r["motion_prompt"]
        prompt = f"{img}, {motion}" if img else motion
        items.append({
            "label": r["label"],
            "first_frame": r["file"],
            "prompt": prompt,
            "image_prompt_en": img,
            "motion": motion,
            "negative": _VIDEO_NEGATIVE,
            "duration_sec": r["duration_sec"],
            "dialogue": " ".join(c["text"] for c in r["cues"]),
        })
    out = {
        "project": {"id": project.id, "name": project.name},
        "script_version": sv.version,
        "note": "逐镜喂图生视频平台：首帧图在 shots/ 下，prompt 已含画面与运镜，可按平台需要再调。",
        "shot_count": len(items),
        "skipped_placeholders": skipped,
        "shots": items,
    }
    return json.dumps(out, ensure_ascii=False, indent=2)


def _ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def subtitles_srt(data: dict) -> str:
    """字幕：每条台词一个 cue（角色名前缀 + 台词），时间取自时间线。"""
    out: list[str] = []
    n = 0
    for r in _timeline(data):
        for cue in r["cues"]:
            n += 1
            out.append(f"{n}\n{_ts(cue['start'])} --> {_ts(cue['end'])}\n{cue['speaker']}：{cue['text']}\n")
    return "\n".join(out)


def build_zip(data: dict, project: Project, out_path: Path) -> dict:
    """把收集好的数据写成漫剧包 zip（纯 CPU/磁盘，不碰 DB），返回报告。"""
    ph_png = placeholder_png()
    report: dict = {
        "project": {"id": project.id, "name": project.name},
        "script_version": data["script"].version,
        "shot_total": 0,
        "shot_with_image": 0,
        "shot_placeholder": 0,
        "placeholder_list": [],
        "missing_files": [],
        "characters": [],
        "missing_ref_characters": [],
    }
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        sv: ScriptVersion = data["script"]
        zf.writestr(
            "script.md",
            f"# {project.name} 剧本（v{sv.version}）\n\n{sv.content}\n",
        )
        zf.writestr("storyboard.md", storyboard_md(data, project, report))

        for sc in data["scenes"]:
            for shot in sc.shots:
                label = shot_label(sc.seq, shot.seq)
                report["shot_total"] += 1
                asset = data["latest_shot_asset"].get(shot.id)
                raw = _asset_bytes(asset) if asset is not None else None
                if raw is None:
                    zf.writestr(f"shots/{label}.png", ph_png)
                    report["shot_placeholder"] += 1
                    report["placeholder_list"].append(label)
                    if asset is not None:
                        report["missing_files"].append(asset.file_path)
                else:
                    zf.writestr(f"shots/{label}.png", raw)
                    report["shot_with_image"] += 1

        for c in data["characters"]:
            entry: dict = {"name": c.name, "ref": False}
            if c.ref_asset_id:
                a = data["asset_by_id"].get(c.ref_asset_id)
                raw = _asset_bytes(a) if a is not None else None
                if raw is not None:
                    fname = f"characters/{safe_name(c.name)}.png"
                    zf.writestr(fname, raw)
                    entry = {"name": c.name, "ref": True, "file": fname}
            if not entry["ref"]:
                report["missing_ref_characters"].append(c.name)
            report["characters"].append(entry)

        # P5 视频化衔接三件套 + P14 生视频平台素材包（纯派生零 LLM）
        timeline = _timeline(data)
        cue_total = sum(len(r["cues"]) for r in timeline)
        report["video_plan"] = {
            "voice_lines": cue_total,
            "total_duration_sec": timeline[-1]["end"] if timeline else 0.0,
            "files": ["voice_script.md", "edit_plan.json", "subtitles.srt", "video_prompts.json"],
        }
        zf.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2))
        zf.writestr("voice_script.md", voice_script_md(data, project))
        zf.writestr("edit_plan.json", edit_plan_json(data, project))
        zf.writestr("subtitles.srt", subtitles_srt(data))
        zf.writestr("video_prompts.json", video_prompts_json(data, project))
    return report


async def export_project(db: AsyncSession, project: Project) -> tuple[Path, dict]:
    """导出漫剧包到系统临时目录，返回 (zip 路径, 报告)。发送完成后调用方删除该文件。

    副作用：project.status 置 "exported"（docs/02 状态机：至少导出过一次）。
    """
    data = await collect(db, project)
    tmp = Path(tempfile.gettempdir()) / f"sa_export_{uuid4().hex}.zip"
    report = build_zip(data, project, tmp)
    project.status = "exported"
    await db.commit()
    return tmp, report
