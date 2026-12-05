"""P13.3 流程动作端点：助手发起的扩写/提取/拆分提案 → 用户确认 / 拒绝 / 任务进度。

执行权只在用户手里：POST approve 才会启动后台任务（与 P7 安装确认同闸）。
"""
from fastapi import APIRouter, Depends, HTTPException, Request

from app.services import flow_actions
from app.services.llm_client import get_llm

router = APIRouter()


@router.post("/projects/{project_id}/flows/{proposal_id}/approve")
async def approve_flow(
    project_id: int, proposal_id: str, llm=Depends(get_llm)
):
    proposal = flow_actions.get_proposal(proposal_id)
    if proposal is None or proposal["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="提案不存在或已过期")
    try:
        return flow_actions.approve_and_start(proposal_id, llm)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/projects/{project_id}/flows/{proposal_id}/reject")
async def reject_flow(project_id: int, proposal_id: str):
    proposal = flow_actions.get_proposal(proposal_id)
    if proposal is None or proposal["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="提案不存在或已过期")
    try:
        return flow_actions.reject(proposal_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/projects/{project_id}/flows/jobs/{job_id}")
async def flow_job(project_id: int, job_id: str):
    job = flow_actions.get_job(job_id, project_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job
