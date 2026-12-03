"""P2 角色端点：形象提示词生成。契约见 docs/04。全异步。"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.schemas import CharacterPromptOut
from app.models.tables import Character, Project
from app.services.character_service import build_character_prompt
from app.services.llm_client import get_llm

router = APIRouter()


@router.post("/characters/{character_id}/prompt", response_model=CharacterPromptOut)
async def character_prompt(
    character_id: int, db: AsyncSession = Depends(get_db), llm=Depends(get_llm)
):
    """生成/更新角色形象提示词（合并澄清画像 + 画风锚点串）。"""
    char = await db.get(Character, character_id)
    if char is None:
        raise HTTPException(status_code=404, detail="character not found")
    project = await db.get(Project, char.project_id)
    result = await build_character_prompt(llm, db, project, char)
    return CharacterPromptOut(**result)
