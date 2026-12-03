"""全局设置端点（P4.5）：LLM 配置读写。保存后即时重建 app.state.llm，无需重启。"""
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.services import llm_settings

router = APIRouter()


class LLMSettingsPatch(BaseModel):
    base_url: str | None = Field(default=None, max_length=512)
    api_key: str | None = Field(default=None, max_length=512)
    model: str | None = Field(default=None, max_length=128)
    context_window: int | None = Field(default=None, gt=0, le=10_000_000)
    # P7：联网检索与对话模型解耦（换供应商只改这里）
    search_kind: str | None = Field(default=None, pattern="^(auto|deepseek_tools|off)$")
    search_base_url: str | None = Field(default=None, max_length=512)
    search_api_key: str | None = Field(default=None, max_length=512)

    @field_validator("base_url", "search_base_url")
    @classmethod
    def _check_base_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return ""
        if not v.startswith(("http://", "https://")):
            raise ValueError("base_url 必须以 http:// 或 https:// 开头")
        return v

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not v:
            raise ValueError("model 不能为空")
        return v

    @field_validator("api_key", "search_api_key")
    @classmethod
    def _strip_key(cls, v: str | None) -> str | None:
        return v.strip() if v is not None else None


@router.get("/settings/llm")
async def get_llm_settings(db: AsyncSession = Depends(get_db)) -> dict:
    stored = await llm_settings.get_stored_llm_config(db)
    cfg, source = llm_settings.resolve_llm_config(stored)
    return llm_settings.public_llm_config(cfg, source)


@router.put("/settings/llm")
async def put_llm_settings(
    body: LLMSettingsPatch, request: Request, db: AsyncSession = Depends(get_db)
) -> dict:
    """部分更新：未传字段保持原值；api_key 传空串表示清除。"""
    patch = body.model_dump(exclude_none=True)
    if not patch:
        raise HTTPException(status_code=422, detail="至少提供一个字段")
    stored = await llm_settings.save_llm_config(db, patch)
    cfg, source = llm_settings.resolve_llm_config(stored)
    # 先换引用、不立刻 close 旧客户端：可能有流式请求正持有旧实例
    request.app.state.llm = llm_settings.build_llm_client(cfg)
    request.app.state.llm_source = source
    return llm_settings.public_llm_config(cfg, source)
