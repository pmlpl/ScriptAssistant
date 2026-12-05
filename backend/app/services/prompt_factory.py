"""P3 提示词工厂（业务层）：把角色卡 / 镜头 / 画风拼成出图提示词。全异步项目中的纯函数。

规则（docs/09 §5，用户 2026-12-01 定；P4.9 修订）：
- 角色图 = appearance_prompt 的英文词条 + 三视图 tag + 画风英文词条
- 镜头图 = 画风 + shots.image_prompt_en + `BREAK` 分段后的各角色 appearance 英文词条
- 负向   = 角色 negative_prompt 的英文词条（模板默认负向在 image_service 再合）
- 锚点串 / image_prompt_en **逐字原样**，这里只做拼接，不改写。

两条铁律（P4.9 实测踩出来的）：
1. **只收纯 ASCII 词条**：SD1.5/SDXL 的 CLIP 都是英文训练，中文会被切成大量无语义 token，
   既白占额度又添噪；负向里的中文（"女性化、长发"）同样是噪声，一律丢弃。
2. **多角色用 `BREAK` 分段**：ComfyUI 原生支持把 BREAK 两侧分别编码成独立 conditioning；
   两个角色的外貌写成一段时模型会串味（实测出过「男性外套 + 女性长发」的混合体）。
"""
from __future__ import annotations

import re

from app.models.tables import Character, Project, Shot
from app.services.context_prefix import STYLE_PLACEHOLDER, style_anchor

# 角色定稿图形态：三视图立绘（docs/08 口径，用户选定）
CHARACTER_SHEET_TAGS = (
    "character sheet, multiple views, front view, side view, back view, "
    "full body, standing, white background"
)
# P8：专供 IP-Adapter 的单人参考图。三视图拼贴稿会让参考图学到白底、排版和多人同框，
# 出图会被洗色、长出竖条；参考图必须是一张干净的单人像。
PORTRAIT_TAGS = (
    "solo, headshot, face closeup, bust shot, head and shoulders, portrait, "
    "looking at viewer, facing front, centered, "
    "plain solid background, soft lighting, "
    "japanese anime style, anime screencap, soft shading, colored illustration"
)
# P11：portrait 还要把画风摁在项目画风上。参考图一旦跑成厚涂写实，
# IP-Adapter 会把这套画风整张带进镜头图（实测：项目日系漫剧 → 出图变厚涂）。
# 反过来 "clean lineart" 太强会出黑白线稿（实测），所以只保留 soft shading。
_PORTRAIT_NEG_EXTRA = (
    "photorealistic, realistic photo, 3d render, thick painting, oil painting, "
    "monochrome, greyscale, sketch, lineart, "
    "full body, full length, legs, standing, sitting, leaning, side view, profile view, "
    "cropped head, hair covering face, multiple people, two people, duplicate, twin, "
    "split image, hair below shoulders, hair past shoulders, "
    "complex background, gradient background, yellow background, outdoors, scenery, "
    # P13.1：助手实测出来的「眼睛/眼镜」缺陷，统一挡在负面，别再指望改角色卡
    "glasses merged with eyes, closed eyes, half-closed eyes, eyes hidden, blank eyes"
)

# P11：角色该有的发色（英文 appearance 里找 "<color> ... hair"）。参考图跑偏会把
# 「锁脸」锁成另一个人——角色卡写「黑色短碎发」，portrait 出了齐刘海蓝发长发。
_HAIR_COLORS = (
    "light brown", "dark brown", "black", "blonde", "brunette", "brown", "red",
    "auburn", "ginger", "orange", "pink", "purple", "blue", "green", "silver",
    "white", "gray", "grey",
)
# 负面里要挡的颜色：**不能把 white/silver/gray 也写进去**——实测 CLIP 的负面绑定不稳，
# "white hair" 写在负面里反而把模型引向了白发（林川 seed 33333 就是白发线稿）。
# P11：颜色守卫**不能写在负面里**——实测 CLIP 的负面绑定不稳：
# 负面挡 "brown hair" 出棕发、挡 "blonde hair" 出金发、挡 "white hair" 出白发。
# 正确做法是把角色该有的发色作为 Danbooru 风格的独立 tag 放在正向最前面（black hair），
# 负面只留长度/风格/姿态/背景/人数这些不会反向触发的项。
_HAIR_GUARD_COLORS: tuple[str, ...] = ()
_LONG_HAIR = ("long hair", "very long hair", "waist-length hair", "floor-length hair")
_LONG_ANY = _LONG_HAIR


def _hair_tags(appearance: str) -> str:
    """角色该有的发色/发型，抽成 Danbooru 风格的独立 tag 放正向最前面。

    比负面排除可靠得多（负面挡颜色会反向触发）。实测：林川 appearance 里的
    "dark brown eyes" 会把 brown 泛化到头发，所以黑发角色额外加一条 "dark hair" 压住。
    """
    low = (appearance or "").lower()
    want = _wanted_hair_color(appearance)
    tags: list[str] = []
    if want:
        tags.append(f"{want} hair")
        if want == "black":
            tags.append("dark hair")
    if re.search(r"\bshort\b[^,]{0,18}hair", low) or "buzz cut" in low:
        tags.append("short hair")
    elif re.search(r"(shoulder|mid|medium)[- ]length", low):
        tags.append("shoulder-length hair")
    elif "long hair" in low:
        tags.append("long hair")
    return ", ".join(tags)


def _wanted_hair_color(text: str) -> str:
    """角色卡里这个角色该有的发色；找不到返回空。"""
    low = (text or "").lower()
    for color in sorted(_HAIR_COLORS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(color)}\b(?=[^,]{{0,24}}\bhair\b)", low):
            return color
    return ""


def _hair_guard(appearance: str) -> str:
    """按角色卡的**发型长度**，生成「这个角色不该有」的长度负面词。

    发色不在这里挡（负面挡颜色会反向触发，见 _HAIR_GUARD_COLORS 的注释），
    改由正向的 _hair_tags() 强化。

    没有守卫时 portrait 会自由发挥：林川角色卡是「黑色短碎发」，出图给了齐刘海蓝发长发，
    而他负面词里的「长发/彩色头发」是中文——被丢弃了，模型根本没收到约束。
    """
    low = (appearance or "").lower()
    parts: list[str] = []
    if re.search(r"\bshort\b[^,]{0,18}hair", low) or "buzz cut" in low:
        parts += list(_LONG_ANY)
    elif re.search(r"(shoulder|mid|medium)[- ]length", low):
        parts += list(_LONG_HAIR)
    elif "long hair" in low:
        parts += ["short hair", "buzz cut", "pixie cut"]
    return ", ".join(dict.fromkeys(parts))

# portrait 模式下从 appearance 里剥掉的构图词（full body 与 upper body 会互相打架）
_PORTRAIT_DROP = {
    "full body", "standing", "cowboy shot", "character sheet", "multiple views",
    "front view", "side view", "back view", "white background", "clean background",
    "portrait", "upper body",
    # P11：体型/腿/鞋会把 portrait 拉成全身像（锁脸参考要脸大、上半身）。
    # 苏晚「slim figure, narrow shoulders」、林川「1.78m tall, broad shoulders, long legs」
    # 都得剥掉，否则出的是全身站像，脸太小没法当参考。
    "slim figure", "slender figure", "tall slender figure", "narrow shoulders",
    "broad shoulders", "long legs", "lean upright build", "slim build", "1.78m tall",
    "tall", "stable posture", "standing posture", "upright build", "wide shoulders",
    "white ankle boots", "white-soled sneakers", "shoes", "sneakers", "boots",
    "black long boots", "legs", "waist", "hips", "full length",
    # P13：portrait 是**脸**的参考图，手里拿着的东西会挡脸（外婆拿蒲扇直接遮住半张脸，
    # 参考图学到的就是「扇子挡嘴」，锁脸时把这套构图一起搬进镜头图）
    "holding", "holds", "handheld", "cart", "teacup", "smartphone", "wrist",
    # P13：角色卡的英文词条是按「半身立绘」写的，里面混着背景/光/姿态/视角。
    # 这些进了 portrait 就是灾难：实测乘务员出成列车车厢背景、表姐出成年夜饭堂屋背景、
    # 周凯出成「双手插兜身体前倾 45 度」——参考图要的是干净正脸，不是一张小剧照。
    "background", "blurred", "blur", "bokeh", "lighting", "cabin", "window",
    "seats", "scenery", "outdoors", "indoor", "leaning", "lean forward", "forward",
    "tilted", "gesturing",
    "pockets", "hip", "posture", "pose", "angle", "view", "body",
    # 画风词交给 PORTRAIT_TAGS + 项目画风统一管，角色自带的画风词会互相打架
    "japanese anime style", "anime style", "manga style", "manga illustration",
    "manhua style", "clean lineart", "clean lines", "flat color", "cel shading",
}


def _strip_tags(text: str, drop: set[str]) -> str:
    """按**整词包含**丢弃词条（不是精确相等）。

    P13 实测踩坑：角色卡英文词条是 "full body character sheet"，而 drop 集合里是
    "full body" / "character sheet" 两个独立项，精确匹配一个都命中不了 →
    portrait 正向里同时留下 "full body character sheet" 和 "headshot, bust shot"，
    模型直接画成「一个大脑袋 + 旁边一个小全身」的拼贴，参考图彻底不能用。
    """
    kept: list[str] = []
    for part in text.split(","):
        tag = part.strip()
        if not tag:
            continue
        low = tag.lower()
        if any(re.search(rf"(?<![a-z]){re.escape(d)}(?![a-z])", low) for d in drop):
            continue
        kept.append(tag)
    return ", ".join(kept)


# ---- P13：有 portrait 参考图时，文本让位给参考图 ----
# 实测（P10/P12）：角色卡写 "black shoulder-length wavy hair"、参考图是棕红长卷发，
# 两边打架时**文本赢**（文本在 prompt 里权重最高，IP-Adapter 只有 0.5-0.85）。
# 参考图本来就把发色发型定死了，文本再写一遍纯属内耗——所以有参考图就剥掉。
_HAIR_WORD = re.compile(r"(?<![a-z])hairs?(?![a-z])", re.IGNORECASE)
# 不含 "hair" 字样、但同样属于发型的词条
_HAIR_STYLE_ONLY = {
    "ponytail", "side ponytail", "high ponytail", "twintails", "twin tails",
    "braid", "braids", "single braid", "french braid", "bangs", "blunt bangs",
    "swept bangs", "pixie cut", "bob cut", "bun", "double bun", "updo",
    "hime cut", "undercut", "dreadlocks",
}


def strip_hair(text: str) -> str:
    """剥掉发色/发型词条，只留脸型/五官/肤色/体型/服装。

    只在「这个角色有 portrait 参考图」时调用：参考图已经决定头发长什么样，
    文本再描述一次会和它抢权重（实测文本必胜，出图与参考图不是一个人）。
    """
    kept: list[str] = []
    for part in (text or "").split(","):
        tag = part.strip()
        if not tag:
            continue
        low = tag.lower()
        if _HAIR_WORD.search(low) or low in _HAIR_STYLE_ONLY:
            continue
        kept.append(tag)
    return ", ".join(kept)


# ---- P13.2：角色卡里的「构图词」不能进镜头提示词 ----
# 实测（镜头 670/691 落库提示词）：镜头写的是 "wide shot / medium shot"，
# 紧接着角色块里又来一句 "full body, standing, character sheet"——两个构图指令互相打架，
# 模型只能折中，于是「场景中景」出成「人物全身站在画面里」。这不是显存问题，是提示词自相矛盾。
_COMPOSITION_TAGS = {
    "full body", "full length", "half body", "upper body", "cowboy shot",
    "portrait", "headshot", "bust shot", "head and shoulders", "close-up",
    "character sheet", "multiple views", "front view", "side view", "back view",
    "three-quarter view", "45 degree angle", "front-facing", "facing viewer",
    "standing", "standing pose", "sitting", "seated", "leaning", "lying",
    "white background", "plain background", "simple background", "clean background",
    "solid background", "plain solid background", "transparent background",
}


def strip_composition(text: str) -> str:
    """剥掉构图/景别/背景/姿态词条（角色卡是「半身立绘」写法，混着这些）。

    镜头该是全景还是特写，由 shots.image_prompt_en 决定；角色块只该回答「这个人长什么样」。
    """
    kept: list[str] = []
    for part in (text or "").split(","):
        tag = part.strip()
        if not tag:
            continue
        low = tag.lower()
        if any(
            re.search(rf"(?<![a-z]){re.escape(d)}(?![a-z])", low) for d in _COMPOSITION_TAGS
        ):
            continue
        kept.append(tag)
    return ", ".join(kept)
# 镜头图通用负面：挡「重墨线/未完成/脏灰/过饱和霓虹」的观感
SHOT_STYLE_NEGATIVE = (
    "thick outlines, heavy ink, gritty, desaturated, sketch, unfinished, "
    "rough lineart, comic panel borders, halftone, vibrant colors, neon colors, "
    "oversaturated, clashing colors, psychedelic colors"
)

# ComfyUI 分段提示词关键字（两侧分别编码，互不稀释）
BREAK = "BREAK"

# Danbooru 风格的人称 tag 前面常带数字（1girl/2boys），后面可能跟复数 s；
# 两侧都要卡「非字母」边界，否则 "manga"/"manhua" 里的 man 会被误判成男性。
_FEMALE = re.compile(r"(?<![a-z])(female|girls?|wom[ae]n)(?![a-z])", re.IGNORECASE)
_MALE = re.compile(r"(?<![a-z])(male|boys?|men|man)(?![a-z])", re.IGNORECASE)


# 区域条件里要剥掉的画风/构图词：它们属于全局，混进人物区域会抢身份权重
_STYLE_NOISE = {
    "japanese anime style", "manga illustration", "anime style", "manhua style",
    "character sheet", "multiple views", "front view", "side view", "back view",
    "white background", "full body", "cowboy shot", "upper body", "portrait",
}


def region_tags(text: str | None) -> str:
    """区域条件用的人物词条：保留身份/服装，剥掉画风与构图词。"""
    return ", ".join(t for t in english_tags(text).split(", ") if t and t.lower() not in _STYLE_NOISE)


def people_tags(characters: list[Character]) -> str:
    """人数标签：SDXL 动漫模型（Danbooru 系）靠 `2people, 1girl, 1boy` 才画得出多个人。

    实测（P4.9）：两个角色的外貌都写进提示词，模型仍只画一个人；补人数标签后可稳定出双人。
    性别从 appearance_prompt 的英文词条推断，推不出就只给人数。
    """
    n = sum(1 for c in characters if english_tags(c.appearance_prompt))
    if n < 2:
        return ""
    tags = [f"{n}people"]
    girls = sum(1 for c in characters if _FEMALE.search(c.appearance_prompt or ""))
    boys = sum(1 for c in characters if _MALE.search(c.appearance_prompt or ""))
    if girls + boys == n:
        if girls:
            tags.append(f"{girls}girl" + ("s" if girls > 1 else ""))
        if boys:
            tags.append(f"{boys}boy" + ("s" if boys > 1 else ""))
    return ", ".join(tags)


def english_tags(text: str | None) -> str:
    """按换行/逗号切词条，只保留纯 ASCII 的；中文词条直接丢弃（不再兜底原样）。"""
    if not text:
        return ""
    terms = [t.strip() for t in text.replace("\n", ",").split(",")]
    return ", ".join(t for t in terms if t and all(ord(ch) < 128 for ch in t))


def style_tags(project: Project) -> str:
    """画风后缀：锚点串逐字原样，但只取英文词条；占位符「未设定画风」不进提示词。

    P13.4：项目画风常常只写中文（「日系漫剧」），english_tags 会整段丢掉——等于**没有画风控制**，
    模型就按角色卡里的 "manga illustration" 自由发挥成重墨线漫画分镜。这里补一张中文→英文的
    常用画风映射，保证「日系漫剧」这类配置真的能进提示词。
    """
    anchor = style_anchor(project)
    if anchor == STYLE_PLACEHOLDER:
        return ""
    explicit = english_tags(anchor)
    # 锚点里已经有英文词条 = 用户自己写清楚了画风，不再追加映射（否则会覆盖用户选择并产生重复词）
    parts = [explicit, "" if explicit else _style_hint(anchor)]
    return ", ".join(dict.fromkeys(p for p in parts if p))


# 中文画风词 → 出图用的英文 tag（按命中顺序拼，去重）
_STYLE_HINTS = (
    ("赛璐璐", "cel shading"),
    ("厚涂", "painterly, thick painting"),
    ("水墨", "ink wash painting"),
    ("古风", "ancient chinese style"),
    ("国漫", "chinese comic style"),
    ("写实", "photorealistic, realistic"),
    ("日系", "japanese anime style, anime screencap, soft shading, pastel colors"),
    ("日漫", "japanese anime style, anime screencap, soft shading"),
    ("漫剧", "japanese anime style, anime screencap, soft shading"),
)


def _style_hint(anchor: str) -> str:
    tags: list[str] = []
    for key, value in _STYLE_HINTS:
        if key in anchor:
            tags.extend(t.strip() for t in value.split(","))
    return ", ".join(dict.fromkeys(tags))


# 角色卡里自带的画风词：画风由项目统一管，角色卡只该写「这个人长什么样」。
# 实测 "manga illustration" 会把整张图拉成重墨线漫画分镜（黑边、硬阴影、低饱和）。
_STYLE_NOISE_ALL = {
    "japanese anime style", "anime style", "manga style", "manga illustration",
    "manhua style", "comic style", "anime", "cel shading", "clean lineart",
    "clean lines", "flat color", "flat colours", "high contrast", "vibrant colors",
    "soft shading", "anime screencap",
}


def strip_style(text: str) -> str:
    """剥掉角色卡里的画风词（画风交给项目级 style_tags 统一控制）。"""
    kept: list[str] = []
    for part in (text or "").split(","):
        tag = part.strip()
        if not tag:
            continue
        low = tag.lower()
        if any(
            re.search(rf"(?<![a-z]){re.escape(d)}(?![a-z])", low) for d in _STYLE_NOISE_ALL
        ):
            continue
        kept.append(tag)
    return ", ".join(kept)


def _join(*parts: str | None) -> str:
    return ", ".join(p for p in parts if p)


def build_character_image_prompt(
    character: Character, project: Project, *, portrait: bool = False
) -> dict[str, str]:
    appearance = english_tags(character.appearance_prompt)
    if portrait:
        positive = _join(
            _hair_tags(appearance),
            _strip_tags(appearance, _PORTRAIT_DROP),
            PORTRAIT_TAGS,
            style_tags(project),
        )
        negative = _join(
            english_tags(character.negative_prompt),
            _hair_guard(appearance),
            _PORTRAIT_NEG_EXTRA,
            "multiple views, character sheet, collage",
        )
        return {"prompt": positive, "negative": negative}
    positive = _join(appearance, CHARACTER_SHEET_TAGS, style_tags(project))
    return {"prompt": positive, "negative": english_tags(character.negative_prompt)}


def involved_characters(
    shot: Shot, characters: list[Character], character_ids: list[int] | None
) -> list[Character]:
    """镜头涉及哪些角色：请求显式传 character_ids 优先；缺省按角色名匹配画面描述/台词。"""
    if character_ids:
        wanted = set(character_ids)
        return [c for c in characters if c.id in wanted]
    return [
        c
        for c in characters
        if c.name and (c.name in (shot.image_desc or "") or c.name in (shot.dialogue or ""))
    ]


def build_shot_image_prompt(
    shot: Shot,
    project: Project,
    characters: list[Character],
    *,
    ref_ids: set[int] | None = None,
) -> dict[str, str]:
    """返回 prompt（整段，记录/兼容用）+ head（画面/画风）+ characters（分角色词条）。

    区域条件模板（双人）用 head/prompt2/prompt3 分开填；普通模板用整段 prompt。

    ref_ids：这批角色里**有 portrait 参考图**的 id 集合。命中的角色从词条里剥掉发色/发型，
    让 IP-Adapter 参考图说话（P10 实测：两边都写时文本赢，出图与参考图对不上）。
    """
    locked = ref_ids or set()

    def appearance_of(c: Character) -> str:
        # 角色卡只该回答「这个人长什么样」：构图、画风都不该从这里出
        tags = strip_style(strip_composition(english_tags(c.appearance_prompt)))
        # getattr：单测里的角色替身不一定带 id，缺省视为「没有参考图」
        return strip_hair(tags) if getattr(c, "id", None) in locked else tags

    scene = _join(style_tags(project), shot.image_prompt_en or "")
    head = _join(people_tags(characters), scene)
    char_parts = [p for p in (appearance_of(c) for c in characters) if p]
    region_parts = [p for p in (region_tags(appearance_of(c)) for c in characters) if p]
    parts = [head, *char_parts] if head else char_parts
    # P13.5：区域采样模板（prompt2/prompt3 分左右半边）**不能**在全局 prompt 里再写人数，
    # 否则全局采样先画一对，两个区域各再画一个 → 一张图三个人（实测镜头 670 出过三胞胎）。
    # head_regions 只给场景，人数交给每个区域自己；
    # 普通/单段模板恰恰相反，必须保留人数标签才能画出两个人，所以它们用 ``head``。
    negative = _join(
        *(english_tags(c.negative_prompt) for c in characters),
        SHOT_STYLE_NEGATIVE,
    )
    return {
        "prompt": f", {BREAK}, ".join(parts),
        "head": head,
        "head_regions": scene,
        "characters": region_parts,
        "negative": negative,
    }
