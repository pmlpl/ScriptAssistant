"""P2 批3：重试与进度回调的单测（不打真实网关）。"""
import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from app.services.llm_client import LLMClient, is_retryable


def _status_error(code: int) -> APIStatusError:
    request = httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")
    response = httpx.Response(code, request=request, json={"error": "gw"})
    return APIStatusError(f"status {code}", response=response, body=None)


def test_log_cache_usage_parses_deepseek_and_fallbacks():
    """缓存命中日志：官方字段 / 旧字段 / 缺失三种情况。"""
    from app.services.llm_client import log_cache_usage

    # DeepSeek 官方字段
    usage = SimpleNamespace(prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20)
    m = log_cache_usage(usage, "json")
    assert m == {"tag": "json", "hit": 80, "miss": 20, "rate": 80.0}

    # OpenAI 旧字段 cached_tokens 兜底
    usage2 = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 30}}
    m2 = log_cache_usage(usage2, "stream")
    assert m2["hit"] == 30 and m2["miss"] == 70 and m2["rate"] == 30.0

    # 网关不透传字段 → 静默跳过
    assert log_cache_usage(None, "json") is None
    assert log_cache_usage(SimpleNamespace(prompt_tokens=10), "json") is None


def test_is_retryable_status_codes():
    assert is_retryable(_status_error(429))
    assert is_retryable(_status_error(503))
    assert is_retryable(_status_error(500))
    assert not is_retryable(_status_error(400))
    assert not is_retryable(ValueError("bad prompt"))


async def test_chat_json_retries_then_succeeds(monkeypatch):
    """429 → 成功：重试一次，记录一次回调。"""
    calls = []

    class Completions:
        def __init__(self):
            self.n = 0

        async def create(self, **kwargs):
            self.n += 1
            if self.n == 1:
                raise _status_error(429)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))]
            )

    comp = Completions()
    retried = []
    c = LLMClient(
        base_url="http://127.0.0.1:9999/v1", api_key="x", model="m",
        max_retries=2, retry_base_delay=0.01,
        on_retry=lambda a, e, d: retried.append((a, type(e).__name__)),
    )
    c._client = SimpleNamespace(
        chat=SimpleNamespace(completions=comp),
        api_key="x", base_url="http://127.0.0.1:9999/v1",
    )

    result = await c.chat_json("sys", "user")
    assert result == {"ok": 1}
    assert comp.n == 2
    assert retried == [(1, "APIStatusError")]


def test_messages_shared_prefix_comes_first():
    """共享前缀必须在最前（DeepSeek 从第 0 token 算缓存前缀）。"""
    from app.services.llm_client import LLMClient

    c = LLMClient(base_url="http://127.0.0.1:9999/v1", api_key="x", model="m")
    msgs = c._messages("任务指令", "触发语", shared_prefix="剧本全文")
    assert msgs == [
        {"role": "system", "content": "剧本全文"},
        {"role": "system", "content": "任务指令"},
        {"role": "user", "content": "触发语"},
    ]
    # 不传前缀时保持原两消息结构
    assert len(c._messages("任务指令", "触发语")) == 2


async def test_chat_json_retries_bad_json_response():
    """reasoning 模型偶发坏 JSON（实测 clarify 撞到）→ 重试拿合规结构。"""
    class Comp:
        def __init__(self):
            self.n = 0

        async def create(self, **kwargs):
            self.n += 1
            content = '{坏JSON' if self.n == 1 else '{"ok": 2}'
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    c = LLMClient(
        base_url="http://127.0.0.1:9999/v1", api_key="x", model="m",
        max_retries=2, retry_base_delay=0.01,
    )
    comp = Comp()
    c._client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    assert await c.chat_json("sys", "user") == {"ok": 2}
    assert comp.n == 2


async def test_chat_json_gives_up_after_max_retries():
    class Completions:
        def __init__(self):
            self.n = 0

        async def create(self, **kwargs):
            self.n += 1
            raise _status_error(503)

    c = LLMClient(
        base_url="http://127.0.0.1:9999/v1", api_key="x", model="m",
        max_retries=2, retry_base_delay=0.01,
    )
    c._client = SimpleNamespace(
        chat=SimpleNamespace(completions=Completions()),
    )
    with pytest.raises(APIStatusError):
        await c.chat_json("sys", "user")
    assert c._client.chat.completions.n == 3  # 首次 + 2 次重试


async def test_chat_stream_retry_before_first_token():
    """首 token 前失败 → 重试；首 token 后失败 → 不重试（避免重复 token）。"""
    class Comp:
        def __init__(self, fail_before: bool):
            self.n = 0
            self.fail_before = fail_before

        async def create(self, **kwargs):
            self.n += 1
            if self.n == 1:
                raise _status_error(503)
            if self.fail_before:
                raise _status_error(503)
            return _stream(["你", "好"])

    async def _stream(tokens):
        for t in tokens:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))])

    c = LLMClient(
        base_url="http://127.0.0.1:9999/v1", api_key="x", model="m",
        max_retries=1, retry_base_delay=0.01,
    )
    comp = Comp(fail_before=False)
    c._client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    out = [tok async for tok in c.chat_stream("sys", "user")]
    assert out == ["你", "好"]
    assert comp.n == 2  # 重试了一次

    # 首 token 后断流：不重试，直接把已收到的 token 交出去后结束
    class CompMidFail:
        def __init__(self):
            self.n = 0

        async def create(self, **kwargs):
            self.n += 1

            async def gen():
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="A"))])
                raise _status_error(503)

            return gen()

    c2 = LLMClient(
        base_url="http://127.0.0.1:9999/v1", api_key="x", model="m",
        max_retries=2, retry_base_delay=0.01,
    )
    cm = CompMidFail()
    c2._client = SimpleNamespace(chat=SimpleNamespace(completions=cm))
    with pytest.raises(APIStatusError):
        [tok async for tok in c2.chat_stream("sys", "user")]
    assert cm.n == 1  # 首 token 后失败未重试


def test_cache_usage_prefix_baseline_logs_but_keeps_return(monkeypatch):
    """P1：基线对比只加日志，返回结构与主日志格式都不变。"""
    from app.services import llm_client

    class Recorder:
        def __init__(self):
            self.calls: list[tuple[str, tuple]] = []

        def info(self, *args, **kwargs):
            self.calls.append(("info", args))

        def warning(self, *args, **kwargs):
            self.calls.append(("warning", args))

    rec = Recorder()
    monkeypatch.setattr(llm_client, "logger", rec)
    usage = SimpleNamespace(prompt_cache_hit_tokens=1920, prompt_cache_miss_tokens=300)
    m = llm_client.log_cache_usage(usage, "json", prefix_chars=3097)

    assert m == {"tag": "json", "hit": 1920, "miss": 300, "rate": 86.5}
    infos = [a[0] for level, a in rec.calls if level == "info" and a]
    assert any(s.startswith("cache_usage tag=") for s in infos)
    assert any(s.startswith("cache_prefix_baseline tag=") for s in infos)
    # 1920 / int(3097*0.7)=2167 ≈ 88.6%，不算退化，不告警
    assert not [c for c in rec.calls if c[0] == "warning"]


def test_cache_usage_warns_on_degraded_but_not_cold_start(monkeypatch):
    """P1：冷启动不告警；骤降才提示人工判断，且明确不自动预热。"""
    from app.services import llm_client

    warnings: list[tuple] = []

    class Recorder:
        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            warnings.append(args)

    monkeypatch.setattr(llm_client, "logger", Recorder())

    llm_client.log_cache_usage(
        SimpleNamespace(prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=2413),
        "json", prefix_chars=3097,
    )
    assert warnings == []  # hit=0 是冷启动/换版本后的正常现象

    llm_client.log_cache_usage(
        SimpleNamespace(prompt_cache_hit_tokens=320, prompt_cache_miss_tokens=2000),
        "json", prefix_chars=3097,
    )
    assert len(warnings) == 1
    assert "不自动预热" in warnings[0][0]
