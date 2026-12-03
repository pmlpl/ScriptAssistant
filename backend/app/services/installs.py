"""P7：安装提案 → 用户确认签发一次性 token → 执行装节点包 / 下模型。

硬闸（用户要求「先问意见」）：
  模型只能调 propose_install（无副作用）；真正执行的 install_node_pack / download_model
  必须带 confirm_token，而 token 只有 `POST /installs/proposals/{id}/approve`（用户点确认）
  才能签发，10 分钟内一次性。模型自己拿不到 token。
来源白名单：github.com / huggingface.co / hf-mirror.com / civitai.com（提案与执行两处都校验）。
"""
from __future__ import annotations

import asyncio
import re
import secrets
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import settings

_ALLOWED_HOSTS = {
    "github.com",
    "www.github.com",
    "huggingface.co",
    "www.huggingface.co",
    "hf-mirror.com",
    "civitai.com",
    "www.civitai.com",
}
_TOKEN_TTL_SEC = 600
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

PROPOSALS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def check_source(url: str) -> str:
    """只接受白名单域名，返回 host。"""
    host = (urlparse(url).hostname or "").lower()
    if host not in _ALLOWED_HOSTS:
        raise ValueError(
            f"来源不在白名单：{host or url!r}（只允许 github.com / huggingface.co / "
            "hf-mirror.com / civitai.com）"
        )
    return host


def check_name(name: str) -> str:
    name = (name or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError(f"名字不合法：{name!r}（只允许字母数字 _ - .，≤64 字符）")
    return name


def create_proposal(
    kind: str,
    name: str,
    url: str,
    reason: str = "",
    *,
    folder: str = "",
    size_bytes: int = 0,
) -> dict[str, Any]:
    """助手侧唯一可见的「安装」动作：只登记提案，不产生任何副作用。"""
    if kind not in ("node_pack", "model"):
        raise ValueError(f"kind 只支持 node_pack / model，收到 {kind!r}")
    check_source(url)
    name = check_name(name)
    proposal = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "name": name,
        "url": url,
        "reason": (reason or "").strip()[:300],
        "folder": (folder or "").strip() or ("ultralytics/bbox" if kind == "model" else ""),
        "size_bytes": int(size_bytes or 0),
        "status": "pending",
        "created_at": _now(),
        "token": "",
        "token_expires": 0.0,
    }
    PROPOSALS[proposal["id"]] = proposal
    return dict(proposal)


def get_proposal(proposal_id: str) -> dict[str, Any] | None:
    return PROPOSALS.get(proposal_id)


def approve(proposal_id: str) -> dict[str, Any]:
    """用户点「同意」→ 签发一次性 token（不执行安装）。"""
    proposal = PROPOSALS.get(proposal_id)
    if proposal is None:
        raise ValueError(f"提案 {proposal_id} 不存在或已过期")
    if proposal["status"] != "pending":
        raise ValueError(f"提案已是 {proposal['status']}，不能重复确认")
    proposal["token"] = secrets.token_urlsafe(24)
    proposal["token_expires"] = time.time() + _TOKEN_TTL_SEC
    proposal["status"] = "approved"
    return {
        "confirm_token": proposal["token"],
        "expires_in": _TOKEN_TTL_SEC,
        "proposal": _public(proposal),
    }


def reject(proposal_id: str) -> dict[str, Any]:
    proposal = PROPOSALS.get(proposal_id)
    if proposal is None:
        raise ValueError(f"提案 {proposal_id} 不存在或已过期")
    if proposal["status"] == "pending":
        proposal["status"] = "rejected"
    return _public(proposal)


def consume_token(token: str, kind: str) -> dict[str, Any]:
    """执行前校验 token：必须存在、未过期、未用过、kind 对得上。"""
    token = (token or "").strip()
    if not token:
        raise ValueError("缺少 confirm_token：安装类动作必须先由用户在界面上确认")
    for proposal in PROPOSALS.values():
        if proposal.get("token") and secrets.compare_digest(proposal["token"], token):
            if proposal["status"] != "approved":
                raise ValueError("该确认已使用或已失效，请重新向用户提案")
            if time.time() > float(proposal.get("token_expires") or 0):
                proposal["status"] = "expired"
                raise ValueError("确认已过期（10 分钟），请重新向用户提案")
            if proposal["kind"] != kind:
                raise ValueError(f"确认类型不匹配：token 对应 {proposal['kind']}")
            proposal["status"] = "executing"
            return dict(proposal)
    raise ValueError("confirm_token 无效：只能由用户在界面确认后签发")


def start_execution(proposal: dict[str, Any]) -> dict[str, Any]:
    job = {
        "id": uuid.uuid4().hex[:12],
        "proposal_id": proposal["id"],
        "kind": proposal["kind"],
        "name": proposal["name"],
        "status": "running",
        "phase": "准备",
        "message": "",
        "log": [],
        "started_at": _now(),
    }
    JOBS[job["id"]] = job
    asyncio.create_task(_run(job, proposal))
    return dict(job)


def get_job(job_id: str) -> dict[str, Any] | None:
    return JOBS.get(job_id)


def approve_and_start(proposal_id: str) -> dict[str, Any]:
    """用户点「同意」→ 签发 token 并立即执行。

    参数（kind/name/url/folder）全在提案里，让模型再转述一次没有收益：
    它可能误判「已经装过」而不调工具，也可能传错参数。用户点击本身就是授权。
    """
    issued = approve(proposal_id)
    proposal = PROPOSALS[proposal_id]
    proposal["status"] = "executing"
    job = start_execution(proposal)
    return {**issued, "job": job}


async def _run(job: dict[str, Any], proposal: dict[str, Any]) -> None:
    try:
        if proposal["kind"] == "node_pack":
            await _install_node_pack(job, proposal)
        else:
            await _download_model(job, proposal)
        job["status"] = "done"
        job["phase"] = "完成"
    except Exception as exc:  # noqa: BLE001 - job 失败要能回报给用户
        job["status"] = "error"
        job["phase"] = "失败"
        job["message"] = str(exc)


def _comfy_dir() -> Path:
    if not settings.comfyui_dir:
        raise ValueError(
            "未配置 COMFYUI_DIR（ComfyUI 安装目录，含 custom_nodes 与 .venv），"
            "请在 .env 里填好后再试"
        )
    return Path(settings.comfyui_dir)


# 清掉本机 git 的全局代理：代理客户端关掉后 127.0.0.1:xxxx 连不上，clone 会在 1ms 内失败
_GIT = ("git", "-c", "http.proxy=", "-c", "https.proxy=")


def _resolve_git_url(url: str) -> str:
    """GitHub 直连在国内超时：命中 github.com 时加配置的镜像前缀（如 https://gh-proxy.com）。"""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("github.com", "www.github.com") and settings.github_mirror:
        return f"{settings.github_mirror.rstrip('/')}/{url}"
    return url


async def _install_node_pack(job: dict[str, Any], proposal: dict[str, Any]) -> None:
    check_source(proposal["url"])
    root = _comfy_dir()
    custom_nodes = root / "custom_nodes"
    dest = custom_nodes / proposal["name"]
    if dest.exists():
        raise ValueError(f"{dest} 已存在，先手动删除或换个名字")
    job["phase"] = "克隆仓库"
    await _cmd(job, [*_GIT, "clone", "--depth", "1", _resolve_git_url(proposal["url"]), str(dest)])
    req = dest / "requirements.txt"
    python = root / ".venv" / "Scripts" / "python.exe"
    if req.exists():
        if not python.exists():
            raise ValueError(f"找不到 ComfyUI 的 Python：{python}")
        job["phase"] = "安装依赖"
        await _cmd(
            job,
            [str(python), "-m", "pip", "install", "-r", str(req),
             "--disable-pip-version-check", "--no-input"],
        )
    job["message"] = "已装好；需要重启 ComfyUI 才会加载新节点"


def _resolve_download_url(url: str) -> str:
    """HF 直连在国内不可达：命中 huggingface.co 时自动换成配置的镜像端点。"""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("huggingface.co", "www.huggingface.co") and settings.hf_endpoint:
        mirror = settings.hf_endpoint.rstrip("/")
        return url.replace(f"{parsed.scheme}://{parsed.netloc}", mirror, 1)
    return url


def _model_dest_dir(folder: str) -> Path:
    """模型落盘目录：检测模型（ultralytics/*）必须落在 ComfyUI **实例**的 models 目录。

    实机日志（Impact Subpack 启动时打的）只注册了实例目录：
        [Impact Subpack] ultralytics_bbox: <实例目录>\\models\\ultralytics\\bbox
    这套 ComfyUI 没有注册 `download_model_base`，共享目录那份不会被扫到——
    P7 下到共享目录的 hand_yolov8n.pt 就是「装了但 ComfyUI 认不出」。

    其余模型目录（checkpoints / loras / ipadapter / clip_vision…）走共享目录：
    ComfyUI Desktop 用 extra-model-paths 把它挂成额外路径，能被枚举到。
    """
    if folder.replace("\\", "/").startswith("ultralytics") and settings.comfyui_dir:
        return Path(settings.comfyui_dir) / "models" / folder
    return Path(settings.comfyui_models_dir or "") / folder


async def _download_model(job: dict[str, Any], proposal: dict[str, Any]) -> None:
    check_source(proposal["url"])
    folder = proposal.get("folder") or "checkpoints"
    is_detector = folder.replace("\\", "/").startswith("ultralytics")
    if not settings.comfyui_models_dir and not (is_detector and settings.comfyui_dir):
        raise ValueError("未配置 COMFYUI_MODELS_DIR（ComfyUI 的 models 目录），无法下载")
    url = _resolve_download_url(proposal["url"])
    filename = Path(urlparse(url).path).name or f"{proposal['name']}.bin"
    if not filename:
        raise ValueError("无法从 URL 推断文件名")
    dest_dir = _model_dest_dir(folder)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    tmp = dest.with_suffix(dest.suffix + ".part")
    job["phase"] = "下载"
    job["log"].append(f"GET {url}")
    total = 0
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True, trust_env=True
    ) as client:
        async with client.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise ValueError(f"下载失败 HTTP {resp.status_code}：{url}")
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            with tmp.open("wb") as fh:
                async for chunk in resp.aiter_bytes(1024 * 1024):
                    fh.write(chunk)
                    done += len(chunk)
                    if total:
                        job["message"] = f"{done / 1048576:.1f} / {total / 1048576:.1f} MB"
    tmp.replace(dest)
    job["message"] = f"已保存到 {dest}（{dest.stat().st_size / 1048576:.1f} MB）"


async def _cmd(job: dict[str, Any], args: list[str]) -> None:
    """执行外部命令并回灌日志（不经过 shell，参数直接传）。

    不用 asyncio.create_subprocess_exec：uvicorn 在 Windows 上跑 SelectorEventLoop，
    该循环不支持子进程，会抛一个**没有消息**的 NotImplementedError（任务只显示「失败」）。
    改在线程里跑同步 subprocess，任何事件循环都能用。
    """
    job["log"].append("$ " + " ".join(args))
    proc = await asyncio.to_thread(
        subprocess.run,
        args,
        capture_output=True,
        encoding="utf-8",
        errors="ignore",
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    for line in out.splitlines():
        if line.strip():
            job["log"].append(line.rstrip())
    job["log"] = job["log"][-80:]
    if proc.returncode != 0:
        # 失败原因全在输出里（git/pip 都把错误打到 stderr），必须带出来
        outs = [x for x in job["log"][-6:] if not x.startswith("$ ")]
        tail = "；".join(outs[-3:])
        raise ValueError(
            f"命令失败（exit {proc.returncode}）：{args[0]}"
            + (f" —— {tail}" if tail else " —— 没有任何输出")
        )


def recent_proposals(limit: int = 8) -> list[dict[str, Any]]:
    """最近提案（不含 token）。助手靠它判断「是不是已经提过、用户有没有确认」。"""
    return [
        {
            "id": p["id"],
            "kind": p["kind"],
            "name": p["name"],
            "status": p.get("status", ""),
        }
        for p in sorted(
            PROPOSALS.values(), key=lambda x: x.get("created_at", ""), reverse=True
        )[:limit]
    ]


def recent_jobs(limit: int = 5) -> list[dict[str, Any]]:
    """最近安装/下载任务，带日志尾巴——失败原因必须可见（内存态，重启即清空）。"""
    return [
        {
            "id": j["id"],
            "kind": j.get("kind", ""),
            "name": j.get("name", ""),
            "status": j.get("status", ""),
            "phase": j.get("phase", ""),
            "message": j.get("message", ""),
            "log_tail": j.get("log", [])[-8:],
        }
        for j in sorted(
            JOBS.values(), key=lambda x: x.get("started_at", ""), reverse=True
        )[:limit]
    ]


def list_installed() -> dict[str, Any]:
    """只读审计：已装节点包（目录名）+ 辅助模型（ultralytics/bbox 文件）+ 最近任务。"""
    packs: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    if settings.comfyui_dir:
        root = Path(settings.comfyui_dir) / "custom_nodes"
        if root.exists():
            for p in sorted(root.iterdir()):
                if p.is_dir() and not p.name.startswith("__"):
                    packs.append({"name": p.name, "path": str(p)})
    if settings.comfyui_models_dir:
        base = Path(settings.comfyui_models_dir) / "ultralytics" / "bbox"
        if base.exists():
            for p in sorted(base.glob("*.pt")):
                models.append(
                    {"name": p.name, "size_mb": round(p.stat().st_size / 1048576, 1)}
                )
    return {
        "node_packs": packs,
        "models": models,
        "jobs": recent_jobs(),
        "proposals": recent_proposals(),
    }


def _public(proposal: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in proposal.items() if k not in ("token", "token_expires")}
