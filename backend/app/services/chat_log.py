"""P4.3 对话消息日志（chat_messages）：对话气泡的唯一事实源。全异步。

设计：
- **后端服务层落库**：expand（用户输入 / 剧本全文）、clarify（回答 / 提问 / 落库结果）、
  split / extract / 批量出图（结果通知）在各流程的关键节点写入；纯前端本地产生的消息
  （闲聊守门、客户端错误）由 POST /projects/{id}/chat_messages 补录。
- **只存定型后的消息**：流式 token、progress 等瞬态不落库，前端实时态仍走内存；
  刷新后 GET 列表回放，文案由前端按 meta 派生（实时与回放同一规则）。
- 两条写入路径：请求内已有会话用 add_message(db, …)；后台任务 / 出错兜底（请求会话可能已失效）
  用 log_event() 开独立短会话，失败只记日志不影响主流程。
"""
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import SessionLocal  # 测试 monkeypatch chat_log.SessionLocal 生效
from app.models.tables import ChatMessage

logger = logging.getLogger("app.chat_log")

ROLES = ("user", "assistant", "system")
KINDS = ("", "done", "ask", "error", "warn")


async def add_message(
    db: AsyncSession,
    project_id: int,
    role: str,
    text: str,
    kind: str = "",
    meta: dict | None = None,
    *,
    commit: bool = False,
) -> ChatMessage:
    """请求会话内追加一条消息（默认只 flush，随业务 commit 一起落库）。"""
    msg = ChatMessage(project_id=project_id, role=role, kind=kind, text=text, meta=meta)
    db.add(msg)
    await db.flush()
    if commit:
        await db.commit()
    return msg


async def log_event(
    project_id: int,
    role: str,
    text: str,
    kind: str = "",
    meta: dict | None = None,
) -> ChatMessage | None:
    """独立短会话写入（后台任务 / 出错兜底）；失败只记日志，返回 None。"""
    try:
        async with SessionLocal() as db:
            msg = await add_message(db, project_id, role, text, kind, meta, commit=True)
            return msg
    except Exception:  # noqa: BLE001 - 日志兜底不能拖垮主流程
        logger.exception("chat_log 写入失败 project=%s role=%s", project_id, role)
        return None


async def list_messages(
    db: AsyncSession, project_id: int, after_id: int | None = None
) -> list[ChatMessage]:
    """按写入顺序（id 升序）取项目对话；after_id 用于增量拉取。"""
    q = select(ChatMessage).where(ChatMessage.project_id == project_id)
    if after_id is not None:
        q = q.where(ChatMessage.id > after_id)
    q = q.order_by(ChatMessage.id)
    return list((await db.execute(q)).scalars().all())


def batch_summary(job: dict) -> str:
    """批量出图结束通知文案（job 快照与 chat_messages 共用同一字符串）。"""
    p = job.get("progress") or {}
    bits = [f"出图 {p.get('generated', 0)}/{p.get('total', 0)}"]
    if p.get("skipped"):
        bits.append(f"跳过 {p['skipped']}")
    if job.get("blocked"):
        bits.append(f"无英文tag {len(job['blocked'])}")
    if job.get("errors"):
        bits.append(f"失败 {len(job['errors'])}")
    head = "批量出图终止" if job.get("status") == "error" else "批量出图结束"
    return f"{head}：{' · '.join(bits)}"
