"""P7 安装确认端点：提案查询 / 用户同意（签发 token）/ 拒绝 / job 进度 / 已装审计。契约见 docs/04。"""
from fastapi import APIRouter, HTTPException

from app.services import installs

router = APIRouter()


@router.get("/installs/proposals/{proposal_id}")
async def get_proposal(proposal_id: str):
    proposal = installs.get_proposal(proposal_id)
    if proposal is None:
        raise HTTPException(status_code=404, detail=f"提案 {proposal_id} 不存在或已过期")
    return installs._public(proposal)


@router.post("/installs/proposals/{proposal_id}/approve")
async def approve_proposal(proposal_id: str, start: bool = True):
    """用户点「同意」：签发一次性 confirm_token（10 分钟），默认立即开始执行。

    `start=false` 只签发不执行（保留给需要模型再介入的旧调用方）。
    """
    try:
        return installs.approve_and_start(proposal_id) if start else installs.approve(proposal_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/installs/proposals/{proposal_id}/reject")
async def reject_proposal(proposal_id: str):
    try:
        return installs.reject(proposal_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/installs/jobs/{job_id}")
async def get_job(job_id: str):
    job = installs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@router.get("/installs/installed")
async def list_installed():
    """只读审计：已装节点包 + 辅助模型（不参与日常流程）。"""
    return installs.list_installed()
