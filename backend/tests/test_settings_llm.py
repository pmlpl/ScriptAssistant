"""P4.5 全局 LLM 设置：来源兜底、部分更新、密钥不回显、保存后即时生效。"""
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.main import app
from app.models.tables import AppSetting
from app.services import llm_settings


@pytest.fixture(autouse=True)
async def _close_rebuilt_llm():
    """PUT 会重建真实 LLMClient（不发网络），用完关闭连接池。"""
    yield
    llm = getattr(app.state, "llm", None)
    if llm is not None and hasattr(llm, "aclose"):
        await llm.aclose()


@pytest.fixture()
def env_llm(monkeypatch):
    """.env 兜底值固定化，避免测试读到本机真实 Key。"""
    monkeypatch.setattr(
        llm_settings,
        "settings",
        SimpleNamespace(
            llm_base_url="https://env.example/v1",
            llm_api_key="sk-env-secret-1234",
            llm_model="env-model",
            llm_context_window=1_000_000,
            search_kind="auto",
            search_base_url="",
            search_api_key="",
        ),
    )


async def test_get_llm_settings_defaults_to_env(client, env_llm):
    r = await client.get("/api/settings/llm")
    assert r.status_code == 200
    data = r.json()
    assert data["source"] == "env"
    assert data["base_url"] == "https://env.example/v1"
    assert data["model"] == "env-model"
    assert data["context_window"] == 1_000_000
    assert data["api_key_set"] is True
    assert "sk-env-secret" not in r.text  # 密钥不回显


async def test_put_model_only_keeps_env_key_and_rebuilds_client(
    client, env_llm, db_session_factory
):
    r = await client.put("/api/settings/llm", json={"model": "new-model"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "new-model"
    assert body["source"] == "db"
    assert body["api_key_set"] is True  # 未传 key → 继续用 .env
    assert app.state.llm.model == "new-model"  # 即时重建
    assert app.state.llm_source == "db"

    async with db_session_factory() as db:
        row = await db.scalar(select(AppSetting).where(AppSetting.key == "llm"))
        assert row.value == {"model": "new-model"}  # 不把 .env 密钥复制进库

    again = (await client.get("/api/settings/llm")).json()
    assert again["model"] == "new-model" and again["source"] == "db"


async def test_put_full_config_masks_key(client, env_llm, db_session_factory):
    r = await client.put(
        "/api/settings/llm",
        json={
            "base_url": "http://127.0.0.1:9999/v1",
            "api_key": "sk-user-secret-9999",
            "model": "mock",
            "context_window": 32000,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["base_url"] == "http://127.0.0.1:9999/v1"
    assert body["model"] == "mock"
    assert body["context_window"] == 32000
    assert body["api_key_set"] is True
    assert "sk-user-secret" not in r.text
    assert app.state.llm.model == "mock"

    async with db_session_factory() as db:
        row = await db.scalar(select(AppSetting).where(AppSetting.key == "llm"))
        assert row.value["api_key"] == "sk-user-secret-9999"


async def test_put_empty_key_clears_and_disables(client, env_llm):
    await client.put("/api/settings/llm", json={"api_key": "sk-user-secret"})
    r = await client.put("/api/settings/llm", json={"api_key": ""})
    assert r.status_code == 200
    assert r.json()["api_key_set"] is False
    assert app.state.llm is None


async def test_put_validation(client, env_llm):
    assert (await client.put("/api/settings/llm", json={})).status_code == 422
    assert (await client.put("/api/settings/llm", json={"model": "   "})).status_code == 422
    assert (await client.put("/api/settings/llm", json={"base_url": "ftp://x"})).status_code == 422
    assert (await client.put("/api/settings/llm", json={"context_window": 0})).status_code == 422


async def test_health_uses_effective_model(client, env_llm):
    await client.put("/api/settings/llm", json={"model": "runtime-model"})
    r = await client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["llm_model"] == "runtime-model"
    assert data["llm_configured"] is True
    assert data["llm_source"] == "db"
