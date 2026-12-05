"""意图路由（P4.4）：对话输入 → chat / expand / revise / unclear，纯规则、零 LLM。

设计依据（2026-12-02 调研业界做法：多级意图路由漏斗、AgentRT 两级路由、「宁可漏调不可错调」）：
1. 先规则后模型：这里只做零成本启发式；判不准一律回「确认」（unclear / needs_confirm），
   绝不回退到执行——执行扩写要 3-4 分钟且花真钱，错调的代价远高于漏调；
2. 咨询句式 ≠ 指令：「能不能 / 可以帮我…吗 / 如何 / 为什么」是咨询，除非同时带产物动词；
3. 参数不全不执行：扩写的素材 = 故事梗概，没有素材的「写个剧本」先确认；
4. 高成本动作渐进确认：短指令 / 泛化动词（优化、改改）先弹确认，带足素材的长梗概直接跑。

输入只有文本 + 项目当前形态（有无剧本），不读对话历史（单轮即够用，多轮上下文留 P5+）。
"""
from __future__ import annotations

import re

INTENTS = ("chat", "expand", "revise", "extract", "unclear")

_GREET = re.compile(
    r"^(你好|您好|hi|hello|hey|嗨|哈喽|在吗|早上好|下午好|晚上好|谢谢|多谢|辛苦了|再见|拜拜|ok|好的|嗯+)[!！。.~～\s]*$",
    re.IGNORECASE,
)
_CAPABILITY = re.compile(
    r"(你是谁|你是做什么|你是啥|你叫什么|能做什么|会做什么|会什么|怎么用|怎么使用|有什么功能|有哪些功能|介绍一下你|介绍下你|能帮我什么|使用说明|帮助)"
)
# 咨询句式：疑问词或句尾「吗/么」，或「能不能 / 可不可以 / 是否」
_INTERROG = re.compile(r"(吗[?？。!！\s]*$|么[?？。!！\s]*$|？|\?|能不能|可不可以|能否|是否|如何|怎么|为什么|为啥|什么是|是什么|有没有|可不可以)")
# 修订动词：对「已有剧本」做改动
_REVISE = re.compile(
    r"(优化|润色|修改|改成|改一下|改改|调整|重写|改写|续写|扩写|换个|换一个|加点|加一些|删掉|删除|缩短|加长|丰富|加强|补充|再写|修改版|第二版|上一版|上一版基础上|基于)"
)
# 明确提问句（内容讨论）→ 对话问答；只有同时带命令式改写才走修订
_ASK = re.compile(
    r"(我想问|想问问|想问一下|请问|你觉得|你认为|为什么|为啥|是不是|是否|怎么理解|什么意思|怎么看|怎么样|好不好|对不对|行不行)"
)
_IMPERATIVE = re.compile(
    r"(帮我改|帮我写|请改|请写|把.{0,20}改|重写|改写|优化一下|直接改|生成一|扩写一)"
)
# 出图/做角色图类指令 → 对话（当前对话不直接触发出图，由右栏按钮执行）
_IMAGE = re.compile(
    r"(角色图|镜头图|出图|生成图|做图|做角色|做镜头|开始做|出角色|出镜头|跑图|批量出图|形象图)"
)
# 角色提取/创作角色卡类指令 → extract：意图层此前没有这个出口，
# 「创作」命中扩写动词 +「角色」被当泛化词剥掉，实测弹了「扩写剧本」确认卡（P13 走查反馈）
_CHARACTERS = re.compile(
    r"(提取角色|创建角色|创作角色|产出角色|生成角色|抽角色|建角色|角色提取|角色卡|角色设定)"
)
# 提到「图/立绘」的是出图指令（chat 有出图工具），不是建角色卡，要排除掉
_CHARACTERS_EXCLUDE = re.compile(r"(角色图|形象图|立绘|三视图)")
# 安装/环境配置类指令 → 对话：比「带素材的长文本」更具体，必须先拦
# （用户实测：一段 100 字的「装 IP-Adapter」说明被 ③ 当成故事梗概直接扩写了）
_INSTALL = re.compile(
    r"(安装|装个|装一下|装上|装好|节点包|插件|权重文件|权重模型|模型文件|下载模型|"
    r"IP-?Adapter|CLIP ?Vision|依赖包|环境配置|自定义节点)",
    re.IGNORECASE,
)
_SCRIPT_ACTION = re.compile(r"(写一|写个|写篇|重写|改写|扩写|续写|润色|优化剧本|修改剧本)")
# 创作动词：产出新剧本
# 「产出」不在表里时，实测「产出剧本吧」被判成 chat，助手空承诺了四轮（P13 走查反馈）
_EXPAND = re.compile(r"(写一|写个|写篇|写剧|编剧|扩写|创作|生成|来一|给我一|做一个|做一集|改编|产出)")
_STORY_MATERIAL_MIN = 30  # 故事梗概起码这个长度才算「带素材」
_GENERIC_WORDS = re.compile(
    r"(剧本|故事|分镜|角色|一下|一个|这个|那个|帮我|麻烦|请你|请|可以|能|可能|我|你|的|了|吗|呢|吧|啊|把|给|在|更|更加|再|点|些|下|文字|内容|情节|台词)"
)


def _strip_generic(text: str) -> int:
    """去掉泛化词后剩余的实体字符数——用来区分「优化剧本」与「把结局改成团圆」。"""
    return len(_GENERIC_WORDS.sub("", text).strip("，。！？,.!?、；;：: \n"))


def classify(text: str, has_script: bool) -> dict:
    """返回 {intent, needs_confirm, generic}。

    intent        chat / expand / revise / unclear
    needs_confirm True 表示执行前先让用户点「开始」
    generic       去掉泛化词后几乎没剩内容（指令没说具体要什么）
    """
    t = (text or "").strip()
    core = re.sub(r"[\s，。！？,.!?、；;：:~～…—-]", "", t)
    n = len(core)
    generic = _strip_generic(t) <= 2

    # ① 问候 / 能力询问 → 闲聊
    if _GREET.match(t) or (n <= 20 and _CAPABILITY.search(t)):
        return {"intent": "chat", "needs_confirm": False, "generic": generic}
    # ①b 明确提问句 → 对话问答（除非同时带命令式改写要求）
    if _ASK.search(t) and not _IMPERATIVE.search(t):
        return {"intent": "chat", "needs_confirm": False, "generic": generic}
    # ①e 角色提取/建角色卡 → extract（弹确认卡再跑：提取会覆盖现有 characters 表）。
    # 必须排在 ①c 之前：「产出角色内容」含「出角色」会被 _IMAGE 拦去 chat；
    # 带问号的咨询（怎么提取角色）仍走 chat。
    if (
        _CHARACTERS.search(t)
        and not _CHARACTERS_EXCLUDE.search(t)
        and not _SCRIPT_ACTION.search(t)
        and not _INTERROG.search(t)
    ):
        return {"intent": "extract", "needs_confirm": True, "generic": False}
    # ①c 出图/做角色图类指令 → 对话（避免误判成「新写 / 修订」弹选择）
    if _IMAGE.search(t) and not _SCRIPT_ACTION.search(t):
        return {"intent": "chat", "needs_confirm": False, "generic": generic}
    # ①d 安装/环境类指令 → 对话（长文本会命中 ③「带素材」，必须排在它前面）
    if _INSTALL.search(t) and not _SCRIPT_ACTION.search(t):
        return {"intent": "chat", "needs_confirm": False, "generic": generic}
    is_question = bool(_INTERROG.search(t))
    wants_revise = bool(_REVISE.search(t))
    wants_expand = bool(_EXPAND.search(t))

    # ② 纯咨询（疑问句式且没有任何产物动词，或主语是「你/您」在问助手本身）→ 闲聊
    asking_about_assistant = is_question and core.startswith(("你", "您"))
    if (is_question and not wants_revise and not wants_expand) or asking_about_assistant:
        return {"intent": "chat", "needs_confirm": False, "generic": generic}

    # ③ 带素材的长文本 → 直接执行（有剧本且提到修订 → 改上一版，否则新扩写）
    if n >= _STORY_MATERIAL_MIN:
        intent = "revise" if (wants_revise and has_script) else "expand"
        return {"intent": intent, "needs_confirm": False, "generic": False}

    # ④ 短文本：按动词分派；没说具体要什么（去掉泛化词 < 10 字）一律先确认
    needs_confirm = generic or _strip_generic(t) < 10
    if wants_revise:
        intent = "revise" if has_script else "expand"
        return {"intent": intent, "needs_confirm": needs_confirm, "generic": generic}
    if wants_expand:
        return {"intent": "expand", "needs_confirm": needs_confirm, "generic": generic}

    # ⑤ 极短且无动词（今天天气不错 / 随便聊聊）→ 闲聊；其余不猜，交给前端弹「选一个」
    if n <= 12:
        return {"intent": "chat", "needs_confirm": False, "generic": generic}
    return {"intent": "unclear", "needs_confirm": True, "generic": generic}


CONFIRM_WORDS = re.compile(r"^(好|好的|ok|okay|可以|行|是|是的|确认|确定|开始|继续|要|嗯+|yes|y|go)[!！。.\s]*$", re.IGNORECASE)
CANCEL_WORDS = re.compile(r"^(不|不用|不要|不用了|算了|取消|不了|否|no|n|停)[!！。.\s]*$")


def is_confirm(text: str) -> bool:
    return bool(CONFIRM_WORDS.match((text or "").strip()))


def is_cancel(text: str) -> bool:
    return bool(CANCEL_WORDS.match((text or "").strip()))
