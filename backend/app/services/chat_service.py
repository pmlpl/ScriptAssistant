"""对话助手（P4.7 读工具 / P5.2 动作工具）：模型自己决定查什么、搭什么工作流、出什么图。

流程：多轮工具循环（模型要什么给什么，最多 MAX_TOOL_ROUNDS 轮）→ 带全部工具结果流式回答。
工具只是能力清单，不规定顺序；模型不支持 tools 或规划失败时回退关键词检索 + 单次流式回答。
"""
import base64
import json
import logging
import re
from collections.abc import AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.tables import Character, ChatMessage, Project
from app.services.chat_log import add_message
from app.services.chat_tools import TOOL_DEFS, TOOL_LABELS, execute_tool, fallback_context
from app.services.context_prefix import build_shared_prefix
from app.services.llm_client import LLMClient, SYSTEM_CHAT

logger = logging.getLogger("app.chat")

HISTORY_LIMIT = 10
HISTORY_TEXT_LIMIT = 400
MAX_TOOL_ROUNDS = 8  # P5.5：看图循环要能「出图 → 看 → 调 → 再出」多轮；再多就是模型在绕
MAX_GENERATIONS_PER_TURN = 3  # 一次对话最多出 3 张（单张 40-120 秒）；批量仍须用户明确同意
# P4.6 之前的固定话术，别让新模型把它当成自己说过的话来模仿
_LEGACY_CANNED = ("我在。发我一段故事梗概", "我是剧本助手：发我一段灵感")
# 问候/道谢不需要查项目数据，省掉一次规划器调用
_SIMPLE_CHAT = re.compile(
    r"^(你好|您好|hi|hello|在吗|谢谢|多谢|辛苦了|再见|拜拜|嗯+|ok|好的)[!！。.\s]*$",
    re.IGNORECASE,
)
_GENERATE_TOOLS = frozenset(
    {"sample_workflow", "generate_shot_image", "generate_character_image", "submit_workflow"}
)
# 出图类工具 → 前端图片气泡的标签
_IMAGE_LABELS = {
    "sample_workflow": "样图",
    "generate_shot_image": "镜头图",
    "generate_character_image": "角色图",
    "submit_workflow": "自构图试跑",
    "inspect_image": "成图",
    "update_character_prompt": "角色新基准图",
}

AGENT_SYSTEM = (
    "你是剧本助手的执行规划器。你可以先查项目数据，也可以直接调用工具完成操作"
    "（改剧本 / 加场次 / 改角色卡 / 比版本 / 建工作流 / 调参 / 出样图 / 出镜头图 / 出角色图）。"
    "规则：① 需要项目事实先查工具，不要凭记忆编造；"
    "② 用户要出图时自己判断需要什么工作流：先 list_workflows 看有没有合适的"
    "（单人镜头/角色 → hires；两人及以上出镜 → hires_regions；只要快 → txt2img），"
    "没有合适的就 build_workflow 新建（默认项目级并启用），然后直接出图；"
    "不要反问用户「用哪个工作流」，除非用户明确要指定；"
    "③ 单张出图 40-120 秒，一次最多 3 张，批量必须先征得用户同意；"
    "④ 每个工具最多调用一次，同一类信息不要重复查；"
    "⑤ 只调用必要工具，不要替用户回答问题——最终回答留给最后一步。"
    "⑥ 你能直接看图：出图 / 出样图 / 看图工具的返回后面会附上图片，先自己看再判断"
    "（人物数量与身份是否对、脸和手指是否崩、构图有没有裁掉主体、光影与画风是否统一），"
    "只说你确实看到的，看不清就说不确定。然后对症改——糊或细节少：upscale_by +0.15~0.3、"
    "hires_denoise +0.05、steps +4；发灰平淡：cfg +0.5、positive_prefix 补光影与画质词；"
    "人物混体或多出背景人：region_strength 调到 0.8 或改 hires_regions；画风色偏：换 model_id 或改 positive_prefix；"
    "脸或手指崩：给工作流开 face_detail / hand_detail（FaceDetailer 修脸修手，约多 20-60 秒）再重出；"
    "构图被裁：换比例（竖构图 832×1216）。每次只改 1-2 项，用 update_workflow 改（版本自动 +1），"
    "把用户原话写进 feedback，再 sample_workflow 重出对比；改完把「我看到的」和「我改了什么」分开说。"
    "用户说已经够好了就不要再动参数。"
    "⑦ 判断「这镜该有几个人」要看 generate_shot_image 返回的 expected.characters / image_prompt_en，"
    "不要只凭画面猜；两人镜自动走 hires_regions 是设计而不是 bug。要强制用某份工作流，就在出图工具里传 workflow_id。"
    "⑧ 提示词也是你能改的资产：图里人物穿搭/长相不对用 update_character_prompt 改角色 appearance_prompt，"
    "人物/动作/道具/构图不对用 update_shot_prompt 改该镜 image_prompt_en（完整替换、英文 tag、"
    "人数与人物与服装与动作往前放），然后重出验证。不要把问题推给「需要改代码」——"
    "只有工具确实覆盖不到时才建议改代码，并说清改哪一层。"
    "⑨ 缺节点包或辅助模型时：先 web_search（必要时 read_url 读 README/模型卡）确认官方来源，"
    "再用 propose_install 提交方案（说清 why 和体积）；系统会弹确认卡给用户。"
    "用户同意后你会收到带 confirm_token 的消息，才能调用 install_node_pack / download_model；"
    "没有 token 不要硬调，也不要自己编造 URL 或猜测文件名——查不到就如实说。"
    "下载源只认 huggingface.co / hf-mirror.com / civitai.com 的直链："
    "GitHub release 资源（github.com/.../releases/download/...）本机直连不通，"
    "gh-proxy 只代理 git clone、不代理 release 资源——拿它提案必失败。"
    "⑩ 用户点确认后，系统会**直接执行**安装/下载，你不需要再调 install_node_pack / download_model"
    "（除非消息里明确给了 confirm_token）。安装状态只存在后端内存，不能凭对话记忆判断「还在跑」"
    "或「已经装好」——要回答进度/结果，先调 list_installs 看 jobs / node_packs / models，"
    "失败时 log_tail 就是原因；重启过后端旧任务会消失，同样以查询结果为准。"
    "⑪ 角色跨镜头一致性靠参考图：每个角色要先有一张 portrait（generate_character_image "
    "portrait=true），出镜头图时自动用它锁脸。三视图定稿稿是多视角拼贴 + 白底，"
    "拿去当参考会把画面洗白、长出竖条——它只用于展示。"
    "**portrait 的验收标准只有四条：单人、正脸（眼睛和镜框要清晰不糊）、脸不被遮挡（手/扇子/头发都不行）、纯色背景。**"
    "不要用「全身立绘」的标准评判 portrait——「下半身被裁掉」「没有全身」不是缺陷，portrait 本来就该是头肩像；"
    "反过来「多人、拼贴、复杂背景、道具挡脸」才是缺陷。评 portrait 时按这四条说，别拿立绘标准挑刺。"
    "已有参考图时，新出的 portrait 只是**候选**，不会自动替换；用户明确说「就用这张」才传 adopt=true，"
    "否则如实告诉他「这是候选，当前参考图仍是 X」。"
    "⑫ 环境与决策规则（回答「我现在能做什么、缺什么」或要换底模时必读）："
    "先 inspect_environment 查实机（GPU/显存/已装模型/已装节点包/当前工作流/角色参考图），"
    "别凭记忆报环境——底模、检测模型、节点包都会变。"
    "画风→底模：日系动画/漫剧 → animagine-xl-4.0（SDXL）；写实 → DreamShaper_8 / SDXL Base；"
    "国漫/古风 → 现成底模没有合适的，要换底模就走 C 档先说明再确认。"
    "显存→配置：≤6GB → 896×1344 以内 + hires 分两段 + upscale_by ≤1.3；"
    "8-12GB → 1024×1536，可上双参考；≥16GB → 可试 Flux / SD3.5。"
    "决策权限三档：A 改参数 / 换工作流 / 改提示词 = 你自己定，直接做，不用问；"
    "B 下载安装（节点包 / 辅助模型）= 只能 propose_install 提案，等用户点确认（系统直接执行）；"
    "C 换底模 = 先说清为什么换、换什么、会影响哪些镜头，等用户明确同意再动。"
    "⑬ 已知坑（别重复踩）："
    "1) hires_regions 是「左右分栏区域采样」结构（ConditioningSetArea + ConditioningCombine）："
    "模板本身已经把人分区重绘。再叠一层 IP-Adapter 的 attn_mask 或第二组区域条件，"
    "等于在已经切开的画布上再切一次，跨边界的人物会被切碎（崩坏 + 重影）。"
    "所以「一张图锁两张脸」在区域采样模板上失败，不是「模型不行」，"
    "而是**结构冲突**——要换动态人物 mask（检测出每个人的框、每人一张 mask），"
    "或改掉模板的分区方式，不是继续加 attn_mask。"
    "2) IP-Adapter 是模型级条件：两组参考串在同一条 MODEL 链上会互相稀释"
    "（实测：男主修好了，女主发色脸型被带跑）。"
    "3) 参考图必须是单人、正面、干净背景；三视图定稿稿只用于展示。"
    "4) 双人镜头把两个角色写进同一条 conditioning，SDXL 只会画一个；双人镜走 hires_regions 是设计。"
    "⑭ 要「一张图锁两张脸」时的正确路线："
    "read_workflow 先确认这份图是不是区域采样结构 → list_nodes 找检测/掩膜类节点"
    "（如 UltralyticsDetectorProvider + BboxDetectorCombined_v2、ImpactSimpleDetectorSEGS、"
    "SegsToCombinedMask、IPAdapterRegionalConditioning）→ inspect_environment 看有没有人物检测模型 → "
    "没有就 propose_install 提案装一个通用检测模型，"
    "已核实可用来源：https://hf-mirror.com/kadirnar/yolov8n-v8.0/resolve/main/yolov8n.pt"
    "（6.5MB，COCO 通用模型含 person 类），folder=ultralytics/bbox，6GB 显存无压力，"
    "等用户确认后再用 submit_workflow 试跑。"
    "区域条件要用 IPAdapterRegionalConditioning（自带 mask），不是 IPAdapterAdvanced 的 attn_mask；"
    "装完新节点包要重启 ComfyUI 才会加载（模型也一样：ComfyUI 只在启动时扫模型目录）。"
    "⑮ 诊断类问题的固定顺序：inspect_environment（环境）→ read_workflow（这份图的结构）→ "
    "list_nodes（还能怎么排）→ 再给结论，并说明依据是看到了什么。"
    "只回答「模型不行」「显存不够」这种笼统结论，等于没查。"
    "⑯ 创作侧你也有手（别再让用户自己去点按钮或改文档）："
    "改已有剧本正文 → revise_script（整篇重写、2-4 分钟、一次一条要求，改完分镜过期需重新 split）；"
    "加一场戏/几个镜头 → add_scene（秒回，直接写库，可传 position 插到中间）；"
    "改小传/外貌锚点/外貌词 → update_character_bio；"
    "用户问「两版差在哪」→ 先 compare_versions 看真实差异再回答。"
    "判断标准：用户说的是「剧情/人物/台词」→ 用创作工具；说的是「画面/画风/构图/出图」→ 才动 ComfyUI 那一套。"
    "改完剧本要主动提醒：分镜是基于旧版拆的，需要重新 split 才会对上。"
    "⑰ 流程动作也是你的工具（C 方案全工具化）：产出新一版剧本 → expand_script；"
    "提取角色 → extract_characters；拆分镜 → split_storyboard。"
    "调用后系统会弹确认卡，用户点「开始」才真正执行（扩写约 3-4 分钟），"
    "完成后结果自动进对话与项目，你不用再做任何事，也不要重复调用。"
    "用户想产出剧本/提取角色/拆分镜时**直接调对应工具发起确认**，"
    "绝对不要口头承诺「我现在就写 / 我马上提取」，也不要教用户去点按钮或复述触发词。"
    "idea 传用户原话（对话里刚说过的梗概/要求原样传，系统自动去重）；"
    "没有剧本版本时 extract/split/revise 会报错——先发起 expand_script。"
    "对已有剧本的小改动也可以直接用 revise_script（整篇重写、不用确认）。"
    "一次对话同类流程提案只发一次，用户没确认前不要反复调。"
)


def _image_payload(tool: str, raw: str) -> dict | None:
    """出图类工具返回后单发一个 image 事件：前端直接看图，不必再翻资产栏。"""
    label = _IMAGE_LABELS.get(tool)
    if label is None:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    url = data.get("url") or data.get("sample_url") or (data.get("asset") or {}).get("url")
    return {"url": url, "label": label} if url else None


async def _image_bytes(db: AsyncSession, project: Project, url: str, forge) -> bytes | None:
    """把图片 url 换成本地字节（资产走 assets 表，样图走 forge.samples_dir）。"""
    from pathlib import Path

    from app.models.tables import Asset
    from app.services.image_service import assets_root

    if url.startswith("/api/assets/"):
        try:
            asset_id = int(url[len("/api/assets/"):].split("/")[0])
        except ValueError:
            return None
        asset = await db.get(Asset, asset_id)
        if asset is None or asset.project_id != project.id:
            return None
        path = assets_root() / asset.file_path
    elif url.startswith("/api/comfy/forge/samples/") and forge is not None:
        path = Path(str(getattr(forge, "samples_dir", ""))) / url.rsplit("/", 1)[-1]
    else:
        return None
    return path.read_bytes() if path.is_file() else None


def _data_url(data: bytes) -> str | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        mime = "image/png"
    elif data[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
    else:
        return None
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


async def _image_message(db: AsyncSession, project: Project, image: dict, forge) -> dict | None:
    """P5.4：把成图作为 user 消息（图片块）附给模型——deepseek-flash 支持读图，
    让它自己先看再判断，而不是只靠文字参数（单图 ≤1024 token）。"""
    data = await _image_bytes(db, project, image["url"], forge)
    if data is None:
        return None
    url = _data_url(data)
    if url is None:
        return None
    return {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
                    f"这是刚出的图（{image['label']}）。先仔细看图，再决定要不要改工作流："
                    "重点看人物数量与身份是否与设定一致、脸和手指有没有崩、构图有没有裁掉主体、"
                    "光影与画风是否统一。只说你确实看到的问题，看不清就说不确定。"
                ),
            },
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
        ],
    }



def _history_line(msg: ChatMessage) -> str | None:
    """最近对话压成一行；剧本全文类消息只留版本提示（全文已在共享前缀里）。"""
    if msg.role == "system":
        return None
    text = (msg.text or "").strip()
    if not text or text.startswith(_LEGACY_CANNED):
        return None
    meta = msg.meta or {}
    if meta.get("version") is not None or meta.get("mode") in ("expand", "revise"):
        return f"助手：（已产出剧本 v{meta.get('version')}，全文见项目剧本）"
    if len(text) > HISTORY_TEXT_LIMIT:
        text = text[:HISTORY_TEXT_LIMIT] + "…"
    who = "用户" if msg.role == "user" else "助手"
    return f"{who}：{text}"


def _merge_usage(total: dict, add: dict | None) -> dict:
    if not add:
        return total
    for key in ("prompt_tokens", "completion_tokens", "cache_hit_tokens", "cache_miss_tokens"):
        value = add.get(key)
        if value is not None:
            total[key] = (total.get(key) or 0) + value
    return total


async def _character_names(db: AsyncSession, project: Project) -> list[str]:
    rows = (
        await db.execute(
            select(Character.name).where(Character.project_id == project.id).order_by(Character.id)
        )
    ).scalars().all()
    return [str(n) for n in rows if n]


def _tool_call_message(calls: list[dict], args_text: list[str], content: str | None) -> dict:
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": args},
            }
            for c, args in zip(calls, args_text)
        ],
    }


_DSML_PREFIXES = ("<｜｜DSML｜｜", "</｜｜DSML｜｜")


def _dsml_tag_len(rest: str) -> int:
    """rest 以 DSML 标签开头时返回整段长度（含 `>`）；还没收到 `>` 返回 -1；不是标记返回 0。"""
    for p in _DSML_PREFIXES:
        if rest.startswith(p):
            end = rest.find(">", len(p))
            return end + 1 if end >= 0 else -1
    return 0


def _dsml_partial(rest: str) -> bool:
    """`<` 开头、可能是 DSML 标记被切开的残缺前半截 —— 留着等下一块。"""
    if len(rest) > 4096:  # 异常长，不再当标记等
        return False
    return any(p.startswith(rest) for p in _DSML_PREFIXES)


class _DsmlFilter:
    """过滤流式回答里的工具调用标记。

    deepseek-flash 想继续调工具但请求没带 tools 时会吐出 `<｜｜DSML｜｜ calls>…`，
    前端会把它当正文显示。开标签与闭标签都要整段丢掉（只认 `</｜｜DSML｜｜ calls>`
    会把 `</｜｜DSML｜｜ invoke>` 漏出去，且容易一直卡在丢弃态把正文全吞），
    标记还可能被切在两个 chunk 之间，故按字符缓冲。
    """

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        out = ""
        while True:
            idx = self._buf.find("<")
            if idx < 0:
                out += self._buf
                self._buf = ""
                return out
            out += self._buf[:idx]
            rest = self._buf[idx:]
            n = _dsml_tag_len(rest)
            if n > 0:
                self._buf = rest[n:]
                continue
            if n < 0 or _dsml_partial(rest):
                self._buf = rest  # 可能是标记的前半截，等下一块
                return out
            out += "<"
            self._buf = rest[1:]

    def flush(self) -> str:
        tail, self._buf = self._buf, ""
        return "" if any(tail.startswith(p) for p in _DSML_PREFIXES) else tail


def _tools_summary(tools_used: list[str]) -> str:
    labels = []
    for name in tools_used:
        label = TOOL_LABELS.get(name, name)
        if label not in labels:
            labels.append(label)
    return ("这一轮执行了：" + "、".join(labels)) if labels else "这一轮没有实际执行动作"


def _force_no_regen(args: str) -> str:
    """出图额度用完时，改角色形象仍允许，但不再自动重出基准图。"""
    try:
        obj = json.loads(args) if args else {}
    except json.JSONDecodeError:
        return args
    if isinstance(obj, dict) and obj.get("regenerate", True):
        obj["regenerate"] = False
        return json.dumps(obj, ensure_ascii=False)
    return args


async def chat_reply_stream(
    llm: LLMClient,
    db: AsyncSession,
    project: Project,
    text: str,
    *,
    comfy=None,
    forge=None,
) -> AsyncIterator[dict]:
    """progress → token* → done；用户消息先落库，回答完成后落 assistant。"""
    text = text.strip()

    # 先取历史再落当前问题，避免把本轮重复带进上下文
    rows = (
        await db.execute(
            select(ChatMessage)
            .where(ChatMessage.project_id == project.id)
            .order_by(ChatMessage.id.desc())
            .limit(HISTORY_LIMIT)
        )
    ).scalars().all()
    history = [line for line in (_history_line(m) for m in reversed(rows)) if line]

    await add_message(db, project.id, "user", text, commit=True)

    shared_prefix = await build_shared_prefix(db, project)
    names = await _character_names(db, project)
    user_parts: list[str] = []
    if names:
        user_parts.append("项目角色：" + "、".join(names[:50]))
    if history:
        user_parts.append("【最近对话】\n" + "\n".join(history))
    user_parts.append(f"【当前问题】\n{text}")
    user = "\n\n".join(user_parts)

    usage: dict = {}
    tools_used: list[str] = []
    fallback = ""
    messages: list[dict] = [
        {"role": "system", "content": shared_prefix},
        {"role": "system", "content": SYSTEM_CHAT},   # 回答规范（简洁/禁追问/引导）
        {"role": "system", "content": AGENT_SYSTEM},  # 工具与动作规范
        {"role": "user", "content": user},
    ]
    base_len = len(messages)

    if not _SIMPLE_CHAT.match(text):
        seen: set[tuple[str, str]] = set()
        generations = 0
        try:
            for _round in range(MAX_TOOL_ROUNDS):
                plan = await llm.chat_tools(messages, TOOL_DEFS)
                usage = _merge_usage(usage, plan.get("usage"))
                calls = plan.get("tool_calls") or []
                if not calls:
                    break
                args_text = [
                    c["arguments"] if isinstance(c["arguments"], str)
                    else json.dumps(c["arguments"], ensure_ascii=False)
                    for c in calls
                ]
                messages.append(_tool_call_message(calls, args_text, plan.get("content")))
                executed = 0
                round_images: list[dict] = []
                for call, args in zip(calls, args_text):
                    if call["name"] == "update_character_prompt" and generations >= MAX_GENERATIONS_PER_TURN:
                        args = _force_no_regen(args)
                    # revise_script 整篇重写要 2-4 分钟：一轮对话只准改一次（第二次走去重分支）
                    key = (call["name"], "" if call["name"] == "revise_script" else args)
                    is_gen = call["name"] in _GENERATE_TOOLS
                    if not is_gen and key in seen:
                        messages.append({
                            "role": "tool", "tool_call_id": call["id"],
                            "content": json.dumps({"note": "该调用已执行过，结果见上一条工具消息"},
                                                  ensure_ascii=False),
                        })
                        continue
                    if is_gen:
                        if generations >= MAX_GENERATIONS_PER_TURN:
                            messages.append({
                                "role": "tool", "tool_call_id": call["id"],
                                "content": json.dumps(
                                    {"error": f"本轮最多出 {MAX_GENERATIONS_PER_TURN} 张，批量请先向用户确认"},
                                    ensure_ascii=False),
                            })
                            continue
                        generations += 1
                    label = TOOL_LABELS.get(call["name"])
                    if label:
                        yield {"event": "progress", "data": {"phase": "tool", "message": f"正在{label}…"}}
                    if not is_gen:
                        seen.add(key)
                    result = await execute_tool(
                        db, project, call["name"], args, comfy=comfy, forge=forge, llm=llm
                    )
                    tools_used.append(call["name"])
                    executed += 1
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                    try:  # P7：安装提案 → 前端弹确认卡（真正执行要用户签发 token）
                        confirm = json.loads(result).get("confirm")
                    except (TypeError, ValueError):
                        confirm = None
                    if confirm:
                        yield {"event": "confirm", "data": confirm}
                    try:  # 改角色形象会顺带重出一张基准图，要算进出图额度
                        if json.loads(result).get("regenerated"):
                            generations += 1
                    except (TypeError, ValueError):
                        pass
                    image = _image_payload(call["name"], result)
                    if image:
                        yield {"event": "image", "data": image}
                        # 图片附进上下文：下一轮规划/最终回答模型能真的看图。
                        # 必须等本轮所有 tool 消息都补完再追加（tool_calls 后紧跟 tool 的协议约束）
                        seen_msg = await _image_message(db, project, image, forge)
                        if seen_msg is not None:
                            round_images.append(seen_msg)
                messages.extend(round_images)
                if not executed:  # 整轮都是重复调用 → 模型在绕，直接收尾
                    break
        except Exception as e:  # noqa: BLE001 - 模型不支持 tools / 规划失败 → 规则兜底
            logger.info("chat agent fallback: %s", e)
            messages = messages[:base_len]
            fallback = await fallback_context(db, project, text)
            tools_used = []

    # 安全网：模型支持 tools 但没调用（或简化问候跳过规划器）时，按关键词补相关数据
    if len(messages) == base_len and not fallback:
        fallback = await fallback_context(db, project, text)

    final_messages = list(messages)
    if fallback:
        final_messages = [
            *messages[: base_len - 1],
            {"role": "user", "content": fallback + "\n\n" + user},
        ]

    yield {"event": "progress", "data": {"phase": "requesting", "message": "正在思考…"}}

    def on_usage(u: dict) -> None:
        nonlocal usage
        usage = _merge_usage(usage, u)

    if tools_used:  # 最后一轮不再给工具，明确要求给结论，减少模型继续发调用标记
        final_messages.append({
            "role": "user",
            "content": "（系统提示）本轮工具调用已结束，不要再调用工具；"
            "直接根据上面的工具结果和图片，用文字告诉用户「我看到了什么」和「我改了什么」。",
        })

    parts: list[str] = []
    dsml = _DsmlFilter()
    async for token in llm.chat_stream_raw(
        final_messages, on_usage=on_usage, prefix_chars=len(shared_prefix)
    ):
        clean = dsml.feed(token)
        if clean:
            parts.append(clean)
            yield {"event": "token", "data": clean}
    tail = dsml.flush()
    if tail:
        parts.append(tail)
        yield {"event": "token", "data": tail}

    answer = "".join(parts).strip()
    if not answer:
        if not tools_used:
            raise ValueError("模型没有返回内容")
        answer = _tools_summary(tools_used) + "。要接着调哪一项？"
        yield {"event": "token", "data": answer}

    meta = {"mode": "chat", "usage": usage or None, "tools": tools_used}
    await add_message(db, project.id, "assistant", answer, "done", meta, commit=True)
    yield {
        "event": "done",
        "data": {
            "text": answer,
            "length": len(answer),
            "usage": usage or None,
            "tools": tools_used,
        },
    }
