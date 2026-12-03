"""P2.6：低成本验证脚本单测（全程不发真实 LLM 请求、不连数据库）。

锁住三件事：默认 dry-run 不花钱、probe 关思考且输出极小、成本估算口径正确。
"""
import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "archive_cache_usage.py"
spec = importlib.util.spec_from_file_location("archive_cache_usage", PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_is_peak_official_hours():
    assert mod.is_peak(datetime(2026, 12, 1, 10, 0)) is True   # 周二 10:00 高峰
    assert mod.is_peak(datetime(2026, 12, 1, 15, 0)) is True   # 周二 15:00 高峰
    assert mod.is_peak(datetime(2026, 12, 1, 20, 0)) is False  # 晚间闲时
    assert mod.is_peak(datetime(2026, 12, 5, 10, 0)) is False  # 周六全天闲时


def test_estimate_cost_probe_is_much_cheaper():
    probe = mod.estimate_cost("probe", 8, False)
    full = mod.estimate_cost("full", 8, False)
    assert 0 < probe < full / 10
    assert mod.estimate_cost("probe", 8, True) == pytest.approx(probe * 2)
    assert mod.estimate_cost("full", 8, True) == pytest.approx(full * 2)


def test_completion_tokens_handles_object_and_dict():
    assert mod._completion_tokens(SimpleNamespace(completion_tokens=12)) == 12
    assert mod._completion_tokens({"completion_tokens": 7}) == 7
    assert mod._completion_tokens(None) == 0


async def test_probe_call_disables_thinking_and_caps_output():
    captured: dict = {}

    class Completions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_cache_hit_tokens=1920,
                    prompt_cache_miss_tokens=80,
                    completion_tokens=8,
                )
            )

    fake_llm = SimpleNamespace(
        model="deepseek-flash",
        _client=SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )
    prefix = "【项目剧本全文】测试前缀"
    result = await mod.probe_call(fake_llm, prefix, "split")

    assert captured["extra_body"] == {"thinking": {"type": "disabled"}}
    assert captured["max_tokens"] <= 32
    assert captured["messages"][0] == {"role": "system", "content": prefix}
    assert len(captured["messages"][1]["content"]) < 30
    assert captured["messages"][2] == {"role": "user", "content": "split"}
    assert result["metric"] == {"tag": "json", "hit": 1920, "miss": 80, "rate": 96.0}
    assert result["completion"] == 8


async def test_dry_run_never_touches_llm_or_db(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["archive_cache_usage.py", "--project", "2", "--rounds", "2"]
    )
    called: list[str] = []
    monkeypatch.setattr(mod, "LLMClient", lambda *a, **k: called.append("llm"))
    monkeypatch.setattr(mod, "SessionLocal", lambda *a, **k: called.append("db"))

    await mod.main()
    assert called == []
    out = capsys.readouterr().out
    assert "dry-run" in out
    assert "未发起任何 LLM 请求" in out
    assert "预估费用" in out
