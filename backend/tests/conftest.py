"""测试夹具：aiosqlite 内存库（全异步）+ FakeLLM（不打真实 LLM）。"""
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.comfy.client import get_comfy
from app.comfy import templates as templates_mod
from app.database import get_db
from app.forge.forge import Forge
from app.main import app
from app.models.tables import Base
from app.routers.comfy import get_forge
from app.services import image_service
from app.services import batch_service
from app.services import chat_log
from app.services import exporter as exporter_mod
from app.services.llm_client import get_llm
from tests import fakes

FAKE_SCRIPT = "# 剧本：合租\n\n起：男生到陌生城市找房……承：……转：……合：……"
FAKE_CHAT = "剧本里的平台是陪伴服务设定，没有明说是性交易平台。"

FAKE_CHARS_JSON = """{
  "characters": [
    {"name": "林远", "bio": "刚毕业的程序员，来陌生城市找工作", "anchor": "22岁男性，短黑发，白衬衫，牛仔裤", "props": ["笔记本电脑", "行李箱"]},
    {"name": "苏晴", "bio": "合租房东，居家做设计", "anchor": "24岁女性，齐肩黑直发，米白针织衫", "props": ["马克杯"]}
  ]
}"""

# 澄清状态机：首轮问问题，带回答后给画像
FAKE_CLARIFY_QUESTION = '{"questions":["她的发型和常穿的衣服是什么样？"],"profile":null,"image_prompt_en":null}'
FAKE_CLARIFY_PROFILE = """{
  "questions": [],
  "profile": {
    "anchor": "24岁女性，齐肩黑直发，米白针织衫，浅色牛仔裤，身形清瘦",
    "detail": "外貌清秀，习惯抱臂，口头禅'还好啦'，性格温和内敛",
    "prompt": "齐肩黑直发年轻女性，米白针织衫，浅色牛仔裤，温柔浅笑，柔和自然光",
    "english": "young woman, straight black hair, cream knit sweater, soft light",
    "negative": "畸形手指，多余肢体，丑脸"
  },
  "image_prompt_en": null
}"""
# P4：script / shot:{id} topic 的 done 返回（profile 为 null，shot 带更新后的英文 tag）
FAKE_SCRIPT_DONE_JSON = '{"questions":[],"profile":null,"image_prompt_en":null}'
FAKE_SHOT_DONE_JSON = (
    '{"questions":[],"profile":null,"image_prompt_en":'
    '"1boy, 1girl, eye contact, apartment doorway, warm indoor light, night, warm key light"}'
)

FAKE_CHAR_PROMPT_JSON = """{
  "anchor": "24岁女性，齐肩黑直发，米白针织衫",
  "prompt": "齐肩黑直发年轻女性，米白针织衫，柔和光影，日系漫剧风格",
  "english": "young woman, black straight hair, cream sweater",
  "negative": "低质量，畸形，水印"
}"""

# P3 工坊 LLM 决策（FakeLLM 按「参数决策师」分派）
FAKE_DECISION_JSON = """{
  "model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
  "width": 512, "height": 768, "steps": 24, "cfg": 6.5,
  "sampler": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0,
  "positive_prefix": "masterpiece, best quality",
  "negative": "lowres, bad anatomy",
  "rationale": "6G 显存走 SD1.5 稳妥参数"
}"""

FAKE_SPLIT_JSON = """{
  "scenes": [
    {"seq": 1, "title": "初到陌生城", "summary": "男生拖着行李箱找房",
     "visual_prompt": "车站外广场，阴天，自然光，低饱和冷色调，行李箱",
     "shots": [
       {"seq": 1, "image_desc": "车站外广场，阴天，自然光，低饱和冷色调，行李箱；男生背包回望城市", "dialogue": "旁白：这就是以后要生活的城市", "emotion": "忐忑",
        "shot_size": "全景", "camera_move": "摇", "duration_sec": 4, "transition": "硬切", "sfx": "车站广播",
        "image_prompt_en": "1boy, backpack, looking back at city, station square, overcast sky, low saturation cool tone, suitcase"},
       {"seq": 2, "image_desc": "告示墙前拍照", "dialogue": "旁白：一张张拍下租房信息", "emotion": "平静",
        "shot_size": "近景", "camera_move": "推", "duration_sec": 3, "transition": "硬切", "sfx": "",
        "image_prompt_en": "1boy, taking photo of bulletin board, station square, overcast sky, low saturation cool tone, suitcase"}
     ]},
    {"seq": 2, "title": "签下合租", "summary": "上门发现房东是女生",
     "visual_prompt": "公寓客厅，暖色灯光，米色布艺沙发",
     "shots": [
       {"seq": 1, "image_desc": "开门瞬间两人对视", "dialogue": "男生：怎么是你？", "emotion": "惊讶",
        "shot_size": "特写", "camera_move": "固定", "duration_sec": 5, "transition": "淡入", "sfx": "门铃",
        "image_prompt_en": "1boy, 1girl, eye contact, apartment doorway, warm indoor light"}
     ]}
  ]
}"""


class FakeLLM:
    """替身 LLM：按 system 提示词分派固定返回，全异步、不打网络。

    calls 记录每次 chat_json 的入参，stream_calls 记录每次 chat_stream 的入参，
    供断言共享缓存前缀一致性与 expand 合并 script 澄清问答。
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.stream_calls: list[dict] = []
        self.tool_plans: list[dict] = []
        self.raw_calls: list[dict] = []

    async def chat_tools(self, messages: list[dict], tools: list[dict]) -> dict:
        """规划器替身：问角色/外貌时调 get_character，其余不调工具。"""
        # 快照 messages：多轮工具循环里调用方会继续 append，引用同一 list 会污染历史断言
        self.tool_plans.append({"messages": [dict(m) for m in messages], "tools": tools})
        usage = {"prompt_tokens": 300, "completion_tokens": 20,
                 "cache_hit_tokens": 0, "cache_miss_tokens": 300}
        # 工具轮之后（最后一条是 tool 结果）不再发起调用，模拟真实模型的收尾行为
        if messages and messages[-1].get("role") == "tool":
            return {"content": "", "tool_calls": [], "usage": usage}
        text = str(messages[-1].get("content", "")) if messages else ""
        name = "林远" if "林远" in text else "苏晚" if "苏晚" in text else ""
        if "缺节点" in text or "装个插件" in text:
            return {
                "content": "",
                "tool_calls": [{
                    "id": "call-p7",
                    "name": "propose_install",
                    "arguments": json.dumps({
                        "kind": "node_pack",
                        "name": "ComfyUI-Foo",
                        "url": "https://github.com/a/ComfyUI-Foo.git",
                        "reason": "缺节点",
                    }, ensure_ascii=False),
                }],
                "usage": usage,
            }
        # P13.3 流程动作：当前问题本身就是指令时才发起对应提案（历史区含「已产出剧本 v1」
        # 这类字样，不能按子串匹配——只看【当前问题】尾段并整句匹配）
        tail = text.rsplit("【当前问题】", 1)[-1].strip()
        flow = re.fullmatch(r"(产出剧本吧|产出剧本|提取角色|创作角色|开始创作角色|拆分镜)", tail)
        if flow:
            if tail.startswith(("产出剧本",)):
                name, args = "expand_script", {"idea": tail, "reason": "用户要产出剧本"}
            elif "提取角色" in tail or "创作角色" in tail:
                name, args = "extract_characters", {"reason": "用户要提取角色"}
            else:
                name, args = "split_storyboard", {"reason": "用户要拆分镜"}
            return {
                "content": "",
                "tool_calls": [{
                    "id": "call-flow",
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                }],
                "usage": usage,
            }
        if name and ("外貌" in text or "角色" in text):
            return {
                "content": "",
                "tool_calls": [{
                    "id": "call-1",
                    "name": "get_character",
                    "arguments": json.dumps({"name": name}, ensure_ascii=False),
                }],
                "usage": usage,
            }
        return {"content": "", "tool_calls": [], "usage": usage}

    async def chat_stream_raw(self, messages: list[dict], **kwargs) -> AsyncIterator[str]:
        """工具检索后的最终回答（对话链路）。"""
        self.raw_calls.append({"messages": messages})
        cb_ft = kwargs.get("on_first_token")
        if cb_ft:
            cb_ft(0.01)
        for ch in FAKE_CHAT:
            yield ch
        cb_u = kwargs.get("on_usage")
        if cb_u:
            cb_u({"prompt_tokens": 4200, "completion_tokens": 80,
                  "cache_hit_tokens": 3800, "cache_miss_tokens": 400})

    async def chat_stream(
        self, system: str, user: str, **kwargs
    ) -> AsyncIterator[str]:
        self.stream_calls.append(
            {"system": system, "user": user, "shared_prefix": kwargs.get("shared_prefix")}
        )
        cb = kwargs.get("on_attempt")
        if cb:
            cb(1)
        cb_ft = kwargs.get("on_first_token")
        if cb_ft:
            cb_ft(0.01)
        text = FAKE_CHAT if "对话助手" in system else FAKE_SCRIPT
        for ch in text:
            yield ch
        cb_u = kwargs.get("on_usage")
        if cb_u:
            cb_u({"prompt_tokens": 4200, "completion_tokens": 800,
                  "cache_hit_tokens": 3800, "cache_miss_tokens": 400})

    async def chat_json(self, system: str, user: str, **kwargs) -> dict:
        self.calls.append(
            {"system": system, "user": user, "shared_prefix": kwargs.get("shared_prefix")}
        )
        if "角色分析师" in system:
            return json.loads(FAKE_CHARS_JSON)
        if "角色设定师" in system:
            # P4 三 topic 分派（按 user 首行「澄清主题：」）；有回答 → done，无 → 追问
            answered = "A:" in user
            if "澄清主题：shot:" in user:
                return json.loads(FAKE_SHOT_DONE_JSON if answered else FAKE_CLARIFY_QUESTION)
            if "澄清主题：script" in user:
                return json.loads(FAKE_SCRIPT_DONE_JSON if answered else FAKE_CLARIFY_QUESTION)
            return json.loads(FAKE_CLARIFY_PROFILE if answered else FAKE_CLARIFY_QUESTION)
        if "立绘提示词专家" in system:
            return json.loads(FAKE_CHAR_PROMPT_JSON)
        if "参数决策师" in system:
            return json.loads(FAKE_DECISION_JSON)
        return json.loads(FAKE_SPLIT_JSON)


@pytest.fixture()
async def db_engine():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture()
async def fake_llm() -> FakeLLM:
    """与 client 共用同一个替身实例，测试可直接读取它的调用记录。"""
    return FakeLLM()


@pytest_asyncio.fixture()
async def fake_comfy() -> AsyncIterator["fakes.FakeComfy"]:
    """P3 ComfyUI 替身（tests/fakes.py），与 client 夹具共用同一实例。"""
    return fakes.FakeComfy()


@pytest_asyncio.fixture()
async def fake_forge(fake_comfy, fake_llm, tmp_path) -> Forge:
    """工坊：模板/样图/模型目录全部指向 pytest 临时目录。"""
    return Forge(fake_comfy, fake_llm, models_dir=tmp_path / "models", samples_dir=tmp_path / "samples")


@pytest_asyncio.fixture()
async def db_session_factory(db_engine):
    """测试库里直接开会话（需要绕过 API 预置/篡改数据时用）。"""
    return async_sessionmaker(db_engine, expire_on_commit=False)


@pytest_asyncio.fixture()
async def client(
    db_engine, db_session_factory, fake_llm, fake_comfy, fake_forge, tmp_path, monkeypatch
) -> AsyncIterator[AsyncClient]:
    TestingSession = db_session_factory

    async def override_get_db():
        async with TestingSession() as session:
            yield session

    # P3/P4 路径全部改到临时目录：模板目录、资产落盘根（否则会写进真实 backend/data/）
    monkeypatch.setattr(templates_mod, "WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr(image_service, "BACKEND_DIR", tmp_path)
    monkeypatch.setattr(exporter_mod, "BACKEND_DIR", tmp_path)
    # P4 批量出图后台任务用测试会话工厂（否则会连真实 MySQL）
    monkeypatch.setattr(batch_service, "SessionLocal", db_session_factory)
    # P4.3 对话日志的独立会话路径（后台任务 / 出错兜底）同样指向测试库
    monkeypatch.setattr(chat_log, "SessionLocal", db_session_factory)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_comfy] = lambda: fake_comfy
    app.dependency_overrides[get_forge] = lambda: fake_forge
    app.state.llm = fake_llm
    # 对话动作工具直接读 app.state（不经过依赖注入），测试里也要挂上替身
    app.state.comfy = fake_comfy
    app.state.forge = fake_forge
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    await fake_forge.downloader.aclose()


@pytest.fixture()
def seeded_templates(tmp_path, monkeypatch) -> Callable[..., None]:
    """在临时模板目录里预置 character / shot 两个模板（由真实构建器产出，不是手写）。"""
    from app.comfy import templates as templates_mod
    from app.forge.builder import build_txt2img

    monkeypatch.setattr(templates_mod, "WORKFLOWS_DIR", tmp_path / "workflows")

    def _seed(decision: dict | None = None) -> None:
        base = {
            "model": {"loader": "DiffusersLoader", "model_path": "anything-v5"},
            "width": 512, "height": 768, "steps": 28, "cfg": 7.0,
            "sampler": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0,
            "positive_prefix": "masterpiece, best quality", "negative": "lowres, bad anatomy",
            "rationale": "test", "source": "rule",
        }
        d = {**base, **(decision or {})}
        for kind in ("character", "shot"):
            templates_mod.save_template(kind, kind, "lite", d, build_txt2img(d), d["negative"])

    return _seed


@pytest.fixture()
def make_project(
    client: AsyncClient,
) -> Callable[..., Awaitable[dict]]:
    async def _make(name: str = "测试项目", idea: str = "一个合租故事") -> dict:
        resp = await client.post("/api/projects", json={"name": name, "idea": idea})
        assert resp.status_code == 201
        return resp.json()

    return _make
