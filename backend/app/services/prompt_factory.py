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
PORTRAIT_TAGS = "solo, upper body, portrait, looking at viewer, simple background, soft lighting"
# portrait 模式下从 appearance 里剥掉的构图词（full body 与 upper body 会互相打架）
_PORTRAIT_DROP = {
    "full body", "standing", "cowboy shot", "character sheet", "multiple views",
    "front view", "side view", "back view", "white background", "clean background",
    "portrait", "upper body",
}


def _strip_tags(text: str, drop: set[str]) -> str:
    parts = [p.strip() for p in text.split(",")]
    return ", ".join(p for p in parts if p and p.lower() not in drop)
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
    """画风后缀：锚点串逐字原样，但只取英文词条；占位符「未设定画风」不进提示词。"""
    anchor = style_anchor(project)
    if anchor == STYLE_PLACEHOLDER:
        return ""
    return english_tags(anchor)


def _join(*parts: str | None) -> str:
    return ", ".join(p for p in parts if p)


def build_character_image_prompt(
    character: Character, project: Project, *, portrait: bool = False
) -> dict[str, str]:
    appearance = english_tags(character.appearance_prompt)
    if portrait:
        positive = _join(
            _strip_tags(appearance, _PORTRAIT_DROP), PORTRAIT_TAGS, style_tags(project)
        )
        negative = _join(
            english_tags(character.negative_prompt), "multiple views, character sheet, collage"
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
    shot: Shot, project: Project, characters: list[Character]
) -> dict[str, str]:
    """返回 prompt（整段，记录/兼容用）+ head（画面/画风）+ characters（分角色词条）。

    区域条件模板（双人）用 head/prompt2/prompt3 分开填；普通模板用整段 prompt。
    """
    head = _join(people_tags(characters), style_tags(project), shot.image_prompt_en or "")
    char_parts = [p for p in (english_tags(c.appearance_prompt) for c in characters) if p]
    region_parts = [p for p in (region_tags(c.appearance_prompt) for c in characters) if p]
    parts = [head, *char_parts] if head else char_parts
    negative = _join(*(english_tags(c.negative_prompt) for c in characters))
    return {
        "prompt": f", {BREAK}, ".join(parts),
        "head": head,
        "characters": region_parts,
        "negative": negative,
    }
