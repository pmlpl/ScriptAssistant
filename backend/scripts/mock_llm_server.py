"""本地 mock LLM 服务（OpenAI 兼容 /chat/completions），用于 P1/P2 全链路验收。

运行：uv run uvicorn scripts.mock_llm_server:app --port 9999
按 system 提示词关键词分派返回：expand（流式剧本）/ split / 角色提取 / 澄清 / 角色提示词。
真实网关不稳时用它秒级验证代码链路。
"""
import asyncio
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="MockLLM")

MOCK_SCRIPT = """# 剧本：《远城合租》

## 起
林川本科毕业，拖着行李箱来到离家一千多公里的陌生城市。工作定了，房子没着落，他在出租屋告示墙前一张张拍照对比。

## 承
一张照片吸引了她——发帖的女房东苏晚照片拍得温馨整洁，房租还低，只是合租。电话里苏晚说"急着用钱"，林川没多想就签了约。

## 转
同住一个屋檐下，林川早出晚归，苏晚居家接单赚钱。两人从客气到熟络，晚饭的餐桌越来越热闹。一次深夜喝酒，苏晚微醺，两人合照发进朋友圈。

## 合
照片被家里长辈看到，追问之下两人索性坦白心意。原来"急着用钱"只是借口——苏晚只是想找个看着像好人、不丑的室友。最后，他们真的走到了一起。
"""

MOCK_CHAT = (
    "剧本里的「陪陪」平台目前是陪伴/跑腿类服务设定，没有明说是性交易平台。"
    "如果担心歧义，可以把订单内容改成代遛狗、陪看病这类具体服务。"
)

MOCK_SPLIT = {
    "scenes": [
        {
            "seq": 1, "title": "初到陌生城", "summary": "林川毕业来异乡工作，在告示墙前找房",
            "visual_prompt": "火车站出站广场，阴天漫射光，低饱和冷色调，行李箱与高楼",
            "shots": [
                {"seq": 1, "image_desc": "火车站出站口，林川拖着行李箱仰望高楼", "dialogue": "旁白：这座城市的租金，比想象中贵得多", "emotion": "忐忑", "shot_size": "全景", "camera_move": "摇", "duration_sec": 4, "transition": "硬切", "sfx": "车站广播"},
                {"seq": 2, "image_desc": "告示墙前举着手机逐张拍摄租房信息", "dialogue": "林川：这个贵……这个也贵……", "emotion": "疲惫", "shot_size": "近景", "camera_move": "推", "duration_sec": 3, "transition": "硬切", "sfx": ""},
            ],
        },
        {
            "seq": 2, "title": "一张低租金照片", "summary": "苏晚的租房帖温馨整洁、价格低，林川联系看房",
            "visual_prompt": "廉价公寓客厅，暖黄台灯光，米色布艺沙发，绿植",
            "shots": [
                {"seq": 1, "image_desc": "手机屏幕特写：苏晚的租房帖，客厅温馨整洁", "dialogue": "林川：合租……但这个客厅也太温馨了", "emotion": "好奇", "shot_size": "特写", "camera_move": "固定", "duration_sec": 3, "transition": "硬切", "sfx": "手机提示音"},
                {"seq": 2, "image_desc": "电话通话画面，林川边听边点头", "dialogue": "苏晚（电话）：我急着用钱，你看着靠谱就搬进来吧", "emotion": "轻松", "shot_size": "中景", "camera_move": "固定", "duration_sec": 4, "transition": "淡入", "sfx": ""},
            ],
        },
        {
            "seq": 3, "title": "同檐之下", "summary": "合租日常，两人越走越近，醉酒合照引发坦白",
            "visual_prompt": "夜晚公寓餐桌，暖黄灯光，两副碗筷，窗外城市夜景",
            "shots": [
                {"seq": 1, "image_desc": "夜晚餐桌，两人对坐喝酒，暖黄灯光", "dialogue": "苏晚：其实……房子根本租不出去，我就是想找个好人", "emotion": "微醺吐真", "shot_size": "中景", "camera_move": "推", "duration_sec": 5, "transition": "硬切", "sfx": "杯盏轻碰"},
                {"seq": 2, "image_desc": "朋友圈照片特写，配文与合照", "dialogue": "旁白：家人在照片里看到了答案", "emotion": "暧昧", "shot_size": "特写", "camera_move": "固定", "duration_sec": 3, "transition": "淡出", "sfx": ""},
                {"seq": 3, "image_desc": "两人并肩站在阳台，城市夜景灯火", "dialogue": "林川：那就……正式认识一下？", "emotion": "温暖", "shot_size": "全景", "camera_move": "拉", "duration_sec": 5, "transition": "无", "sfx": "夜风"},
            ],
        },
    ]
}

MOCK_CHARS = {
    "characters": [
        {"name": "林川", "bio": "刚毕业的程序员，来陌生城市找工作，性格务实内向", "anchor": "22岁男性，短黑发，白衬衫，牛仔裤，双肩包", "props": ["行李箱", "手机"]},
        {"name": "苏晚", "bio": "合租房东，居家做设计，表面急着用钱实则挑剔室友", "anchor": "24岁女性，齐肩黑直发，米白针织衫，浅色牛仔裤", "props": ["马克杯"]},
    ]
}

MOCK_CLARIFY_QUESTION = {"questions": ["苏晚的发型、常穿衣服和身材是什么样？"], "profile": None}
MOCK_CLARIFY_PROFILE = {
    "questions": [],
    "profile": {
        "anchor": "24岁女性，齐肩黑直发，米白针织衫，浅色牛仔裤，身形清瘦",
        "detail": "外貌清秀，习惯抱臂，口头禅'还好啦'，性格温和内敛",
        "prompt": "齐肩黑直发年轻女性，米白针织衫，浅色牛仔裤，温柔浅笑，柔和自然光，日系赛璐璐风格",
        "english": "young woman, straight black hair, cream knit sweater, soft light",
        "negative": "畸形手指，多余肢体，丑脸",
    },
}

MOCK_CHAR_PROMPT = {
    "anchor": "24岁女性，齐肩黑直发，米白针织衫",
    "prompt": "齐肩黑直发年轻女性，米白针织衫，柔和光影，日系漫剧风格",
    "english": "young woman, black straight hair, cream sweater",
    "negative": "低质量，畸形，水印",
}


class ChatRequest(BaseModel):
    model: str
    messages: list[dict]
    stream: bool = False
    tools: list | None = None
    tool_choice: str | None = None


def _system(req: ChatRequest) -> str:
    """拼接所有 system 消息。

    真实端点会把「剧本全文 + 画风锚点串」放在第一条 system 作为共享缓存前缀，
    任务指令（含身份词）在第二条；只取第一条会让分派全部落到默认分支。
    """
    return "\n".join(
        str(m.get("content", ""))
        for m in req.messages
        if m.get("role") == "system"
    )


def _user(req: ChatRequest) -> str:
    for m in req.messages:
        if m.get("role") == "user":
            return str(m.get("content", ""))
    return ""


def _mock_split() -> dict:
    """split 返回前给每镜补 image_prompt_en（P3 起镜头必须带英文 tag 才能出图；
    同场景环境 tag 逐字复用，模拟真实 LLM 的铁律⑤）。"""
    out = json.loads(json.dumps(MOCK_SPLIT))
    env_tags = {
        1: "train station exit, skyscrapers, overcast sky, low saturation cool tone, anime style",
        2: "apartment living room, warm indoor light, evening, anime style",
        3: "night dining table, warm yellow lamp light, anime style",
    }
    for sc in out["scenes"]:
        env = env_tags.get(sc.get("seq"), "anime style")
        for sh in sc["shots"]:
            if not sh.get("image_prompt_en"):
                sh["image_prompt_en"] = f"1boy, {env}"
    return out


def _json_content(system: str, user: str) -> str:
    # 注意匹配顺序与特征串：SYSTEM_EXTRACT_CHARS 里也含"分镜"二字（每张分镜复用），
    # 若先用宽泛的"分镜"判断会误命中 split。故角色类判断在前，且 split 用其开头身份串。
    if "角色分析师" in system:
        return json.dumps(MOCK_CHARS, ensure_ascii=False)
    if "角色设定师" in system:
        # 已有回答（A:）→ 给画像；否则追问
        obj = MOCK_CLARIFY_PROFILE if "A:" in user else MOCK_CLARIFY_QUESTION
        return json.dumps(obj, ensure_ascii=False)
    if "立绘提示词专家" in system:
        return json.dumps(MOCK_CHAR_PROMPT, ensure_ascii=False)
    if "你是分镜师" in system:
        return json.dumps(_mock_split(), ensure_ascii=False)
    return json.dumps(_mock_split(), ensure_ascii=False)


def _last_role(req: ChatRequest) -> str:
    return str(req.messages[-1].get("role", "")) if req.messages else ""


def _tool_reply(name: str, args: dict, req: ChatRequest) -> dict:
    return {
        "id": "mock-tool",
        "object": "chat.completion",
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"mock-call-{name}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 300,
            "completion_tokens": 20,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 300,
        },
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if not req.stream and req.tools:
        # 对话规划器：按问题决定是否调工具（模拟 OpenAI tools 协议）
        user = _user(req)
        usage = {
            "prompt_tokens": 300,
            "completion_tokens": 20,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 300,
        }
        # 工具结果回来后收尾，避免 mock 无限调工具
        if _last_role(req) == "tool":
            return {
                "id": "mock-1",
                "object": "chat.completion",
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": MOCK_CHAT},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            }
        # P5.2：动作工具（零成本走查用）
        if "工作流" in user and any(w in user for w in ("搭", "建", "配", "做一套")):
            return _tool_reply("build_workflow", {"kind": "shot", "mode": "hires"}, req)
        if "镜头" in user and "出图" in user:
            return _tool_reply("generate_shot_image", {"scene_seq": 1, "shot_seq": 1}, req)
        # P5.3 看图反馈闭环（零成本走查用）
        if any(w in user for w in ("穿错", "衣服不对", "提示词")):
            return _tool_reply(
                "update_shot_prompt",
                {"scene_seq": 1, "shot_seq": 1,
                 "image_prompt_en": "1girl, 1boy, black turtleneck, dark gray down jacket, holding service slip"},
                req,
            )
        if any(w in user for w in ("糊", "模糊", "崩", "不清楚", "发灰", "偏灰")):
            return _tool_reply(
                "update_workflow",
                {"kind": "shot", "steps": 32, "upscale_by": 1.4, "feedback": user[:40]},
                req,
            )
        if any(w in user for w in ("看图", "什么参数", "这张图", "检查")):
            return _tool_reply("inspect_image", {}, req)
        if any(w in user for w in ("角色", "外貌", "形象", "人设", "设定", "苏晚")):
            return _tool_reply("get_character", {"name": "苏晚"}, req)
        return {
            "id": "mock-1",
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": MOCK_CHAT},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }

    if not req.stream:
        return {
            "id": "mock-1",
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": _json_content(_system(req), _user(req))}, "finish_reason": "stop"}
            ],
        }

    # 流式（expand / 对话问答）：按 8 字符一块吐；对话分支返回短答，避免把整篇剧本当回答
    text = MOCK_CHAT if "对话助手" in _system(req) else MOCK_SCRIPT

    async def gen():
        for i in range(0, len(text), 8):
            chunk = {
                "id": "mock-1",
                "object": "chat.completion.chunk",
                "model": req.model,
                "choices": [{"index": 0, "delta": {"content": text[i : i + 8]}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.01)
        # 流末 usage（与真实 DeepSeek 一致）：前端上下文/命中率指标依赖它
        usage_chunk = {
            "id": "mock-1",
            "object": "chat.completion.chunk",
            "model": req.model,
            "choices": [],
            "usage": {
                "prompt_tokens": 4200,
                "completion_tokens": 80,
                "prompt_cache_hit_tokens": 3800,
                "prompt_cache_miss_tokens": 400,
            },
        }
        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
