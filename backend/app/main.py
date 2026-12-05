"""ScriptAssistant 后端入口（端口 8800）。启动：uv run uvicorn app.main:app --port 8800"""
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.comfy.client import ComfyClient
from app.config import settings
from app.database import SessionLocal, engine, ensure_p2_columns, ensure_p3_columns
from app.forge.forge import Forge
from app.routers import (
    characters,
    comfy,
    flows,
    generate,
    installs,
    projects,
    settings as settings_router,
    workflows,
)
from app.services import llm_settings, workflow_assets
from app.models.tables import Base


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await ensure_p2_columns()  # 旧库补 P2 新列（幂等）
    await ensure_p3_columns()  # 旧库补 P3 新列（幂等）
    # P5.1：把 backend/workflows/*.json 幂等导入为全局工作流资产（首发迁移）
    async with SessionLocal() as db:
        await workflow_assets.seed_from_files(db)
        # P14：已启用 dynamic_mask 资产里烘死的旧锁脸参数（0.85/linear）按新默认重渲（幂等）
        await workflow_assets.refresh_lock_defaults(db)
        await db.commit()
    # LLM 配置：设置页保存的 app_settings 优先，.env 兜底（P4.5）
    async with SessionLocal() as db:
        stored_llm = await llm_settings.get_stored_llm_config(db)
    llm_cfg, llm_source = llm_settings.resolve_llm_config(stored_llm)
    app.state.llm = llm_settings.build_llm_client(llm_cfg)
    app.state.llm_source = llm_source
    # P3：ComfyUI 客户端始终构造（离线按请求探测），工坊挂在其上
    app.state.comfy = ComfyClient(settings.comfyui_base_url)
    app.state.forge = Forge(
        app.state.comfy,
        app.state.llm,
        models_dir=settings.comfyui_models_dir or None,
    )
    yield
    await app.state.forge.downloader.aclose()
    await app.state.comfy.aclose()
    if app.state.llm is not None and hasattr(app.state.llm, "aclose"):
        await app.state.llm.aclose()
    await engine.dispose()


app = FastAPI(title="ScriptAssistant", version="0.2.0", lifespan=lifespan)
app.include_router(projects.router, prefix="/api")
app.include_router(characters.router, prefix="/api")
app.include_router(comfy.router, prefix="/api")
app.include_router(generate.router, prefix="/api")
app.include_router(settings_router.router, prefix="/api")
app.include_router(workflows.router, prefix="/api")
app.include_router(installs.router, prefix="/api")
app.include_router(flows.router, prefix="/api")


@app.get("/api/health")
def health(request: Request) -> dict:
    llm = getattr(request.app.state, "llm", None)
    return {
        "status": "ok",
        "llm_model": getattr(llm, "model", ""),
        "llm_configured": llm is not None,
        "llm_source": getattr(request.app.state, "llm_source", "env"),
    }
