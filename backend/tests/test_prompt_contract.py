"""P2.5 P0：私有 system 指令压缩后的契约锁。

压缩只允许砍解释性冗余。身份特征串（mock/FakeLLM 按它分派）、JSON schema 字段、
执行铁律一个都不能少；同时锁住压缩成果，防止以后又膨胀回去。
"""
from app.services.llm_client import (
    SYSTEM_CHAR_PROMPT,
    SYSTEM_CLARIFY_CHAR,
    SYSTEM_EXTRACT_CHARS,
    SYSTEM_SPLIT,
    extract_json,
)


def test_dispatch_identity_words_survive_compression():
    assert "你是分镜师" in SYSTEM_SPLIT
    assert "角色分析师" in SYSTEM_EXTRACT_CHARS
    assert "角色设定师" in SYSTEM_CLARIFY_CHAR
    assert "立绘提示词专家" in SYSTEM_CHAR_PROMPT


def test_json_schemas_still_parseable():
    split = extract_json(SYSTEM_SPLIT)
    scene = split["scenes"][0]
    for k in ("seq", "title", "summary", "visual_prompt", "shots"):
        assert k in scene
    for k in (
        "seq", "image_desc", "dialogue", "emotion", "shot_size",
        "camera_move", "duration_sec", "transition", "sfx", "image_prompt_en",
    ):
        assert k in scene["shots"][0]

    chars = extract_json(SYSTEM_EXTRACT_CHARS)
    for k in ("name", "bio", "anchor", "props"):
        assert k in chars["characters"][0]

    prompt = extract_json(SYSTEM_CHAR_PROMPT)
    for k in ("anchor", "prompt", "english", "negative"):
        assert k in prompt


def test_rules_survive_compression():
    assert "逐字一致" in SYSTEM_SPLIT
    assert "duration_sec" in SYSTEM_SPLIT
    assert "3-5秒" in SYSTEM_SPLIT
    assert "原样" in SYSTEM_CLARIFY_CHAR
    assert "questions" in SYSTEM_CLARIFY_CHAR and "profile" in SYSTEM_CLARIFY_CHAR
    assert "原样融入" in SYSTEM_CHAR_PROMPT
    assert "纯英文" in SYSTEM_SPLIT and "image_prompt_en" in SYSTEM_SPLIT  # P3 英文 tag 铁律
    for s in (SYSTEM_SPLIT, SYSTEM_EXTRACT_CHARS, SYSTEM_CLARIFY_CHAR, SYSTEM_CHAR_PROMPT):
        assert "JSON" in s  # 输出约束仍在


def test_compression_does_not_regress():
    total = sum(
        len(s)
        for s in (
            SYSTEM_SPLIT,
            SYSTEM_EXTRACT_CHARS,
            SYSTEM_CLARIFY_CHAR,
            SYSTEM_CHAR_PROMPT,
        )
    )
    # P2.5 压缩后基线 1121；P3 split +image_prompt_en 实测 1188；P4 clarify 扩三 topic
    # （script / shot:{id} 的行为与 schema）实测 1482；P11 要求角色负面词必须英文
    # （中文负面词出图时被整条丢弃 = 没写约束）实测 1534，阈值按功能扩容同步放宽
    assert total < 1560, f"私有指令膨胀到 {total} 字符（P11 基线 1534，仅限有意扩容）"
