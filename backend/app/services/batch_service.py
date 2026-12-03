"""P4 批量出图任务：内存 job 状态机（参照 forge jobs 惯例，重启丢失可接受）。

POST /projects/{id}/generate_batch → 202 job_id；GET .../batch_jobs/{job_id} 轮询进度。
设计要点：
- **串行**逐镜出图（RTX 3060 6GB 不并发）；
- **session-per-shot**：每张图独立 DB 会话，单张失败 rollback 不污染后续；
- ComfyOffline 直接终止 job（后续必败）；ComfyJobError / 前置缺失记 errors 继续；
- 缺 image_prompt_en 计 blocked，不调 LLM/Comfy；
- force=False 跳过已 generated 镜头（skipped 计数）；True 全部重抽（旧图保留语义不变）。
- P4.3：终态写 summary 文案 + chat_messages 对话日志（刷新后对话里能看到批量结果）。
出图语义完全复用 image_service.generate_shot（与单张一致：重抽旧图保留、status 落库）。
"""
import asyncio
import logging
from copy import deepcopy
from datetime import datetime
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.comfy.client import ComfyJobError, ComfyOffline
from app.database import SessionLocal  # 测试 monkeypatch batch_service.SessionLocal 生效
from app.models.tables import Character, Project, Scene, Shot
from app.services.chat_log import batch_summary, log_event

logger = logging.getLogger("app.batch")

JOBS: dict[str, dict] = {}  # job_id → 状态（内存，与 forge jobs 同惯例）

_TERMINAL = ("done", "error")


def get_job(job_id: str) -> dict | None:
    job = JOBS.get(job_id)
    return _snapshot(job) if job else None


def list_jobs(project_id: int) -> list[dict]:
    """该项目全部任务快照（创建时间倒序）；刷新页面后前端由此恢复轮询。"""
    jobs = [j for j in JOBS.values() if j["project_id"] == project_id]
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
    return [_snapshot(j) for j in jobs]


def _snapshot(job: dict) -> dict:
    """公开字段深拷贝快照（剔除 _task 等内部键——asyncio.Task 不可 deepcopy/pickle）。"""
    return deepcopy({k: v for k, v in job.items() if not k.startswith("_")})


def job_out(job: dict) -> dict:
    """对外序列化快照。"""
    return _snapshot(job)


def _new_job(project_id: int, scope: str, scene_id: int | None, force: bool) -> dict:
    job_id = uuid4().hex[:12]
    JOBS[job_id] = {
        "id": job_id,
        "kind": "generate_batch",
        "project_id": project_id,
        "scope": scope,
        "scene_id": scene_id,
        "force": force,
        "status": "pending",
        "progress": {"done": 0, "total": 0, "generated": 0, "skipped": 0, "current_label": ""},
        "errors": [],
        "blocked": [],
        "error": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    return JOBS[job_id]


def _shot_label(scene_seq: int, shot_seq: int) -> str:
    return f"S{scene_seq:02d}_{shot_seq:02d}"


async def start_batch(
    project_id: int, scope: str, scene_id: int | None, force: bool, comfy
) -> dict:
    """创建 job 并启动后台串行协程。同项目已有进行中任务 → ValueError → 路由 409。

    启动通知在 create_task 之前写对话日志，保证「已启动」一定排在终态之前。
    """
    for j in JOBS.values():
        if j["project_id"] == project_id and j["status"] not in _TERMINAL:
            raise ValueError("该项目已有进行中的批量出图任务")
    job = _new_job(project_id, scope, scene_id, force)
    scope_label = "整项目" if scope == "project" else "整场景"
    await log_event(project_id, "system", f"批量出图已启动（{scope_label}）",
                    meta={"job_id": job["id"], "scope": scope})
    job["_task"] = asyncio.create_task(_run(job, comfy))
    return _snapshot(job)


async def _run(job: dict, comfy) -> None:
    """后台协程外壳：状态 running → 执行 → 终态写 summary + 对话日志。

    CancelledError（服务关闭）是 BaseException，不被 except Exception 吞掉，也不会写日志。
    """
    job["status"] = "running"
    try:
        ran = await _execute(job, comfy)
    except Exception as e:  # noqa: BLE001 - 后台任务兜底，错误进 job 状态
        logger.exception("batch job %s failed", job["id"])
        job["status"] = "error"
        job["error"] = str(e)
        ran = True
    if ran:
        job["summary"] = batch_summary(job)
        await _log_summary(job)


async def _log_summary(job: dict) -> None:
    """P4.3：批量出图终态写对话日志（独立短会话；失败不影响 job 状态）。"""
    await log_event(
        job["project_id"], "system", batch_summary(job),
        "error" if job["status"] == "error" else "done",
        {"job_id": job["id"], "scope": job["scope"], "progress": deepcopy(job["progress"]),
         "error": job["error"]},
    )


async def _execute(job: dict, comfy) -> bool:
    """逐镜串行出图；返回 False 表示项目不存在（不写对话日志）。"""
    async with SessionLocal() as db:
        project = await db.get(Project, job["project_id"])
        if project is None:
            job["status"] = "error"
            job["error"] = "project not found"
            return False

        # 收集镜头清单（外层只读；出图在内层独立会话进行）
        q = (
            select(Scene)
            .where(Scene.project_id == project.id)
            .options(selectinload(Scene.shots))
            .order_by(Scene.seq)
        )
        scenes = (await db.execute(q)).scalars().all()
        plan: list[tuple[int, int, int]] = []  # (scene_seq, shot_seq, shot_id)
        for sc in scenes:
            if job["scope"] == "scene":
                if job["scene_id"] is None or sc.id != job["scene_id"]:
                    continue
            for shot in sc.shots:
                plan.append((sc.seq, shot.seq, shot.id))
        job["progress"]["total"] = len(plan)

        from app.services.image_service import generate_shot

        for scene_seq, shot_seq, shot_id in plan:
            label = _shot_label(scene_seq, shot_seq)
            job["progress"]["current_label"] = label
            try:
                async with SessionLocal() as shot_db:
                    shot = await shot_db.get(Shot, shot_id)
                    project2 = await shot_db.get(Project, job["project_id"])
                    characters = (
                        await shot_db.execute(
                            select(Character)
                            .where(Character.project_id == job["project_id"])
                            .order_by(Character.id)
                        )
                    ).scalars().all()

                    if not job["force"] and shot.status == "generated":
                        job["progress"]["skipped"] += 1
                        continue
                    if not shot.image_prompt_en:
                        job["blocked"].append(label)
                        continue

                    await generate_shot(
                        shot_db, comfy, shot, project2, list(characters)
                    )
                    job["progress"]["generated"] += 1
            except ComfyOffline as e:
                # 后续必败：直接终止
                job["status"] = "error"
                job["error"] = str(e)
                return True
            except (ComfyJobError, LookupError, ValueError) as e:
                job["errors"].append({"label": label, "ref_id": shot_id, "error": str(e)})
            finally:
                job["progress"]["done"] += 1

    job["status"] = "done"
    return True
