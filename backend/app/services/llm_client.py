"""LLM 客户端（OpenAI 兼容接口，全异步）。

依赖注入设计：路由不直接 import 本模块实例，而是通过 `get_llm` 从 app.state 取，
测试可替换为 FakeLLM（见 tests/conftest.py）。
"""
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException, Request
from openai import AsyncOpenAI, APIConnectionError, APITimeoutError, APIStatusError

logger = logging.getLogger("app.llm_usage")
logger.setLevel(logging.INFO)
# uvicorn 只配置自己的 logger，自定义 logger 默认无 handler 会被吞；
# 挂一个 StreamHandler 保证缓存命中日志在实际服务里可见。
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logger.addHandler(_handler)
logger.propagate = False

# 重试参数：网关实测 429（"60 秒后重试"）/ 503 熔断 / 降级首字节 45s / 偶发全挂
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 5.0  # 退避 5/10/20s；429 按网关提示留足间隔
DEFAULT_TIMEOUT_SEC = 600.0  # 单次请求超时放宽到 10 分钟
HEARTBEAT_SEC = 5.0  # 等待首 token 期间的心跳间隔（进度事件）
# 缓存基线：实测 3097 字符共享前缀 ≈ 2176 token（64 token 对齐），约 0.70 token/字符。
# 只用于「实际 hit vs 预期前缀」的观测，不参与计费；服务端落盘单元边界会让 hit 在 64 的倍数上波动。
PREFIX_TOKENS_PER_CHAR = 0.70
DEGRADED_HIT_RATIO = 0.5  # hit 低于估算前缀的一半时提示人工判断

SYSTEM_EXPAND = (
    "你是资深短剧/漫剧编剧。用户给你一段碎片化的灵感，你要扩写成一篇结构完整的剧本："
    "包含明确的开头、起承转合、结局，人物有名字和小传。"
    "节奏铁律：开头前 3 秒必须有冲突钩子（反常/悬念/危机），之后每 20-30 秒有一次情节推进，"
    "结尾留钩子（悬念或反转），不要平铺直叙。"
    "台词口语化，单人单句不超过 20 字。"
    "只输出剧本正文（Markdown），不要输出任何解释性文字。"
)

# P4.4：在上一版基础上修订（expand use_reference=true）。保留人物/关系/已定稿角色外貌，只按要求改。
SYSTEM_EXPAND_REVISE = (
    "你是资深短剧/漫剧编剧。用户已有一版剧本，下面给你上一版全文、已定稿的角色设定和一条修改要求。"
    "你要在上一版基础上改出新的一版：人物名字、人物关系、已定稿的角色外貌锚点（逐字）一律保留；"
    "只按修改要求调整相关情节与台词，没提到的部分保持上一版原样，不要推倒重来。"
    "节奏铁律：开头前 3 秒必须有冲突钩子（反常/悬念/危机），之后每 20-30 秒有一次情节推进，"
    "结尾留钩子（悬念或反转），不要平铺直叙。台词口语化，单人单句不超过 20 字。"
    "只输出完整的新版剧本正文（Markdown），不要输出任何解释性文字。"
)

# P4.6：对话问答（不是创作动作）。带当前剧本与最近对话，只回答/讨论，不产出剧本。
SYSTEM_CHAT = (
    "你是剧本助手（ScriptAssistant）里的对话助手，正在和用户讨论当前项目。"
    "你能看到当前剧本全文、画风设定和最近对话；需要角色/分镜/资产/澄清记录时，先调用工具读取。"
    "请直接、自然地回答用户的问题，先回答问题本身，再给必要建议；一般不超过 150 字。"
    "规则：①问剧情/人物/设定时，以工具结果或已提供的资料为准；剧本没写不等于角色卡没有；"
    "没有查到就明说，不要编造；"
    "②问平台/行业/创作概念时正常讨论、不回避，涉及成人内容只做创作层面的说明，不生成露骨描写；"
    "③问使用方法时按真实流程回答（扩写 → 拆分分镜 → 提取角色并澄清 → 出图 → 导出），不要编造界面；"
    "④用户要求改剧本/加戏/改人物设定时，**用工具直接改**，不要把活推回给用户："
    "改已有正文用 revise_script（整篇重写，2-4 分钟，一次只提一条要求）、加一场戏用 add_scene、"
    "改小传或外貌用 update_character_bio、问版本差异用 compare_versions；"
    "改完说清「改成了什么 + 分镜是否过期」，不要只回一句「走修订流程」；"
    "⑤工具结果或上下文里已有的外貌/道具/小传/基准图状态视为已确认，禁止再追问或要求用户重复提供；"
    "⑥用户要出角色图/镜头图时，可以用工具直接出（generate_character_image / generate_shot_image），"
    "也可以提示他用中栏/右栏按钮；但不要要求重贴设定；"
    "⑦用户只说「继续/可以/出」等短指令时，先结合最近对话判断；不确定就问「继续哪一步？」；"
    "⑧不要输出分集剧本或分镜表，不要用「作为一个AI」之类套话，不要复述整段剧本。"
)

SYSTEM_SPLIT = (
    "你是分镜师。把剧本拆成场景与镜头，只输出 JSON："
    '{"scenes":[{"seq":1,"title":"标题","summary":"梗概",'
    '"visual_prompt":"空间/天气/光线/色调/标志性道具，可直接出图的环境描述",'
    '"shots":[{"seq":1,"image_desc":"画面细节(须含本场景环境锚点)",'
    '"dialogue":"台词或旁白","emotion":"情绪基调",'
    '"shot_size":"全景/中景/近景/特写",'
    '"camera_move":"推/拉/摇/移/固定","duration_sec":4,'
    '"transition":"硬切/淡入/淡出/无","sfx":"音效，无则空串",'
    '"image_prompt_en":"英文出图tag，逗号分隔"}]}]}。'
    "铁律：①每镜一个动作/情绪，3-5秒；"
    "②visual_prompt 与同场景每镜 image_desc 的环境描述逐字一致；"
    "③景别 全景→中景→近景→特写；④duration_sec 整数；"
    "⑤image_prompt_en 纯英文，同场景环境tag逐字复用。"
    "禁围栏与解释文字。"
)


# ---- P2 角色链路 ----
SYSTEM_EXTRACT_CHARS = (
    "你是剧本角色分析师。提取所有有名字/台词/推动情节的角色，只输出 JSON："
    '{"characters":[{"name":"角色名","bio":"身份/性格/剧情作用，80字内",'
    '"anchor":"年龄+性别+发型发色+脸型五官+体态+固定服装，纯可视描述60-100字",'
    '"props":["随身道具1","标志性道具2"]}]}。'
    "anchor 为后续分镜原样复用的识别锚点，须具体可视、不含抽象形容。"
    "禁输出 JSON 以外文字。"
)

SYSTEM_CLARIFY_CHAR = (
    "你是 AI 漫剧角色设定师。按 user 首行「澄清主题」分派，只输出 JSON："
    "【character:{id}】判断能否稳定出图（外貌/身材/动作/口头禅/服装）。"
    "不足只追问 1 个最关键问题（勿重复已问）："
    '{"questions":["问题"],"profile":null,"image_prompt_en":null}；'
    "足够则给完整画像："
    '{"questions":[],"profile":{"anchor":"锚点串(原样复用不改写)",'
    '"detail":"外貌/身材/动作/口头禅/性格",'
    '"prompt":"80-120字立绘描述，只写可见信息",'
    '"english":"英文关键词串","negative":"负面提示词串"},"image_prompt_en":null}。'
    "【script】澄清创作要素（题材基调/结局走向/篇幅/主角设定），"
    "不足问 1 个；足够输出 {\"questions\":[],\"profile\":null,\"image_prompt_en\":null}。"
    "【shot:{id}】澄清画面细节（构图/焦点/光线/时刻），"
    "不足问 1 个；足够把原英文 tag 与补充合成新 tag："
    '{"questions":[],"profile":null,"image_prompt_en":"纯英文逗号分隔tag"}。'
    "禁输出 JSON 以外文字。"
)

SYSTEM_CHAR_PROMPT = (
    "你是 AI 漫剧角色立绘提示词专家。依角色资料与项目画风锚点产出三段式，只输出 JSON："
    '{"anchor":"锚点串(原样复用不改写)",'
    '"prompt":"80-120字中文立绘描述，只写外貌/身材/服装/姿态",'
    '"english":"英文关键词串",'
    '"negative":"英文负面词串(逗号分隔,纯英文)"'
    "}。"
    "画风锚点串原样融入 prompt，不得改写。"
    "negative 必须纯英文：中文负面词出图时被整条丢弃，等于没写。"
    "禁输出 JSON 以外文字。"
)


def is_retryable(exc: Exception) -> bool:
    """网关不稳的判定：429/5xx/超时/连接断/流中途无内容。"""
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    # httpx 层超时/断连（AsyncOpenAI 底层抛）
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


def _usage_value(usage, key: str) -> int | None:
    """从 usage 取字段，兼容 SDK 对象 / dict / 字段缺失（第三方网关可能不透传）。"""
    if usage is None:
        return None
    if isinstance(usage, dict):
        value = usage.get(key)
    else:
        value = getattr(usage, key, None)
    return int(value) if value is not None else None


def log_cache_usage(usage, tag: str, prefix_chars: int | None = None) -> dict | None:
    """记录缓存命中到日志（DeepSeek usage 字段），返回结构化指标供上层复用。

    DeepSeek 官方默认开启硬盘上下文缓存，usage 含：
      prompt_cache_hit_tokens / prompt_cache_miss_tokens
    第三方网关 / 不支持的服务商可能没有这两个字段，此时静默跳过、不影响主流程。

    prefix_chars 提供时追加「实际 hit vs 估算前缀 token」基线日志；疑似淘汰/前缀变更
    打 WARNING，但**不自动预热**（正常请求本身就会重新落盘，额外预热只多花钱）。
    返回 dict 与主日志格式保持不变，避免影响归档脚本与既有测试。
    """
    hit = _usage_value(usage, "prompt_cache_hit_tokens")
    miss = _usage_value(usage, "prompt_cache_miss_tokens")
    if hit is None or miss is None:
        # 兼容旧字段 OpenAI prompt_tokens_details.cached_tokens
        details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else getattr(usage, "prompt_tokens_details", None)
        cached = _usage_value(details, "cached_tokens")
        if cached is not None:
            total = _usage_value(usage, "prompt_tokens") or 0
            hit, miss = cached, max(total - cached, 0)
    if hit is None or miss is None:
        return None
    total_input = hit + miss
    rate = (hit / total_input * 100) if total_input else 0.0
    logger.info(
        "cache_usage tag=%s hit=%d miss=%d rate=%.1f%%", tag, hit, miss, rate
    )
    if prefix_chars:
        est = int(prefix_chars * PREFIX_TOKENS_PER_CHAR)
        ratio = (hit / est * 100) if est else 0.0
        logger.info(
            "cache_prefix_baseline tag=%s prefix_chars=%d est_prefix_tokens=%d hit=%d hit_vs_est=%.1f%%",
            tag, prefix_chars, est, hit, ratio,
        )
        # hit=0 是冷启动/换版本后的正常现象，不告警；曾经有缓存却骤降才提示人工判断
        if 0 < hit < est * DEGRADED_HIT_RATIO:
            logger.warning(
                "cache_prefix_degraded tag=%s hit=%d est=%d —— 疑似服务端淘汰/前缀变更/落盘单元边界，需人工判断（不自动预热）",
                tag, hit, est,
            )
    return {"tag": tag, "hit": hit, "miss": miss, "rate": round(rate, 1)}


class LLMClient:
    """OpenAI 兼容 chat/completions 封装：流式 + JSON，全部异步，带重试。

    重试只覆盖「还没吐出任何内容」的失败：JSON 一次性拿全量，流在首 token 前
    失败可重来；一旦首 token 已发给调用方就不重试（否则会重复 token）。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        on_retry: Callable[[int, Exception, float], None] | None = None,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.on_retry = on_retry
        # 本机服务（mock/局域网网关）不走系统代理：机器挂代理时
        # httpx 默认 trust_env 会把 127.0.0.1 请求也交给代理，直接 500
        localhost = urlparse(base_url).hostname in ("127.0.0.1", "localhost", "::1")
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            http_client=httpx.AsyncClient(trust_env=not localhost, timeout=timeout),
        )

    async def aclose(self) -> None:
        """关闭底层 HTTP 连接池（应用退出 / 模型配置被替换后清理）。"""
        await self._client.close()

    def _messages(self, system: str, user: str, shared_prefix: str | None = None) -> list[dict]:
        """组装 messages。shared_prefix 放最前（第一条 system），作为跨端点共享的缓存前缀。

        DeepSeek 缓存从第 0 个 token 算前缀：若 split/extract 用不同 system，剧本
        在 user 位会分叉、命中 0；把剧本提到第一条即可让后续调用命中这段长前缀。
        """
        messages: list[dict] = []
        if shared_prefix:
            messages.append({"role": "system", "content": shared_prefix})
        messages += [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return messages

    async def chat_stream(
        self,
        system: str,
        user: str,
        on_attempt: Callable[[int], None] | None = None,
        on_first_token: Callable[[float], None] | None = None,
        on_retry: Callable[[int, Exception, float], None] | None = None,
        shared_prefix: str | None = None,
        on_usage: Callable[[dict], None] | None = None,
    ) -> AsyncIterator[str]:
        """逐 token 流式返回增量文本；首 token 前的失败按退避重试。"""
        messages = self._messages(system, user, shared_prefix)
        async for token in self._stream_messages(
            messages,
            prefix_chars=len(shared_prefix) if shared_prefix else None,
            on_attempt=on_attempt,
            on_first_token=on_first_token,
            on_retry=on_retry,
            on_usage=on_usage,
        ):
            yield token

    async def chat_stream_raw(
        self,
        messages: list[dict],
        on_attempt: Callable[[int], None] | None = None,
        on_first_token: Callable[[float], None] | None = None,
        on_retry: Callable[[int, Exception, float], None] | None = None,
        on_usage: Callable[[dict], None] | None = None,
        prefix_chars: int | None = None,
    ) -> AsyncIterator[str]:
        """直接给定完整 messages 的流式调用（对话工具结果 / 多轮上下文）。"""
        async for token in self._stream_messages(
            messages,
            prefix_chars=prefix_chars,
            on_attempt=on_attempt,
            on_first_token=on_first_token,
            on_retry=on_retry,
            on_usage=on_usage,
        ):
            yield token

    async def _stream_messages(
        self,
        messages: list[dict],
        *,
        prefix_chars: int | None = None,
        on_attempt: Callable[[int], None] | None = None,
        on_first_token: Callable[[float], None] | None = None,
        on_retry: Callable[[int, Exception, float], None] | None = None,
        on_usage: Callable[[dict], None] | None = None,
    ) -> AsyncIterator[str]:
        """流式调用内核：首 token 前失败按退避重试，流末回调 usage。"""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            if on_attempt:
                on_attempt(attempt)
            emitted = False  # create 阶段就失败时也要有定义
            try:
                stream = await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    stream=True,
                    temperature=0.8,
                    stream_options={"include_usage": True},  # 流式末尾 chunk 带 usage
                )
                started = time.monotonic()
                usage = None
                async for chunk in stream:
                    if getattr(chunk, "usage", None) is not None:
                        usage = chunk.usage
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        if not emitted and on_first_token:
                            on_first_token(time.monotonic() - started)
                        emitted = True
                        yield delta
                log_cache_usage(usage, "stream", prefix_chars)
                if on_usage and usage is not None:
                    on_usage({
                        "prompt_tokens": _usage_value(usage, "prompt_tokens") or 0,
                        "completion_tokens": _usage_value(usage, "completion_tokens") or 0,
                        "cache_hit_tokens": _usage_value(usage, "prompt_cache_hit_tokens"),
                        "cache_miss_tokens": _usage_value(usage, "prompt_cache_miss_tokens"),
                    })
                return  # 本轮流正常结束
            except Exception as e:  # noqa: BLE001 - 网关错误形态多，统一判定
                if emitted or not is_retryable(e) or attempt > self.max_retries:
                    raise
                last_exc = e
                delay = self.retry_base_delay * (2 ** (attempt - 1))
                cb = on_retry or self.on_retry
                if cb:
                    cb(attempt, e, delay)
                await asyncio.sleep(delay)
        if last_exc:
            raise last_exc

    async def chat_tools(self, messages: list[dict], tools: list[dict]) -> dict:
        """非流式工具选择：返回 {content, tool_calls, usage}。

        tools 是 OpenAI function schema；模型不支持 tools 时抛出的异常由调用方回退规则检索。
        """
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                resp = await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.3,
                )
                usage = getattr(resp, "usage", None)
                log_cache_usage(usage, "tools")
                msg = resp.choices[0].message if resp.choices else None
                return {
                    "content": (msg.content or "") if msg else "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                        for tc in ((msg.tool_calls or []) if msg else [])
                    ],
                    "usage": {
                        "prompt_tokens": _usage_value(usage, "prompt_tokens") or 0,
                        "completion_tokens": _usage_value(usage, "completion_tokens") or 0,
                        "cache_hit_tokens": _usage_value(usage, "prompt_cache_hit_tokens"),
                        "cache_miss_tokens": _usage_value(usage, "prompt_cache_miss_tokens"),
                    } if usage is not None else None,
                }
            except Exception as e:  # noqa: BLE001
                if not is_retryable(e) or attempt > self.max_retries:
                    raise
                last_exc = e
                delay = self.retry_base_delay * (2 ** (attempt - 1))
                cb = self.on_retry
                if cb:
                    cb(attempt, e, delay)
                await asyncio.sleep(delay)
        if last_exc:
            raise last_exc
        raise RuntimeError("chat_tools 未返回结果")

    async def chat_json(self, system: str, user: str, shared_prefix: str | None = None) -> dict:
        """请求结构化 JSON 并稳健解析；429/503/超时/非法 JSON 按退避重试。

        reasoning 模型偶发输出坏 JSON（实测 clarify 首轮撞到）：这类瞬态故障
        与网关错误同样可重试，重试一次通常就能拿到合规结构。
        """
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                resp = await self._client.chat.completions.create(
                    model=self.model,
                    messages=self._messages(system, user, shared_prefix),
                    temperature=0.3,
                )
                log_cache_usage(
                    getattr(resp, "usage", None), "json",
                    len(shared_prefix) if shared_prefix else None,
                )
                return extract_json(resp.choices[0].message.content or "")
            except Exception as e:  # noqa: BLE001
                # ValueError = extract_json 解析失败（坏 JSON / 没找到对象），同样重试
                retryable = is_retryable(e) or isinstance(e, ValueError)
                if not retryable or attempt > self.max_retries:
                    raise
                last_exc = e
                delay = self.retry_base_delay * (2 ** (attempt - 1))
                if self.on_retry:
                    self.on_retry(attempt, e, delay)
                await asyncio.sleep(delay)
        if last_exc:
            raise last_exc


def extract_json(text: str) -> dict:
    """从 LLM 输出中提取第一个合法 JSON 对象（剥离围栏与前后杂质）。"""
    text = text.strip()
    # 剥 ```json ... ``` 围栏
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            candidate = part.removeprefix("json").strip()
            if candidate.startswith("{"):
                text = candidate
                break
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"LLM 输出中未找到 JSON 对象: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def get_llm(request: Request) -> LLMClient:
    """FastAPI 依赖：从 app.state 取 LLM 客户端（测试时可覆盖）。"""
    llm = request.app.state.llm
    if llm is None:
        raise HTTPException(
            status_code=503,
            detail="LLM 未配置：请在 backend/.env 中填写 LLM_API_KEY 后重启",
        )
    return llm
