"""P11：portrait 必须忠实于角色卡（参考图跑偏 = 锁脸锁错人）。"""
from app.services.prompt_factory import _hair_guard, _hair_tags, build_character_image_prompt


class _Char:
    def __init__(self, appearance, negative="", name="角色"):
        self.appearance_prompt = appearance
        self.negative_prompt = negative
        self.name = name


class _Project:
    id = 1
    name = "P11"
    idea = ""
    style_config = None


def test_hair_guard_excludes_conflicting_length_only():
    """颜色走正向 tag，负面只管长度。"""
    guard = _hair_guard("28-year-old man, short black textured hair, pale cool skin")
    assert "long hair" in guard and "waist-length hair" in guard
    for color in ("black hair", "brown hair", "blonde hair", "white hair"):
        assert color not in guard


def test_hair_guard_keeps_chestnut_brown_for_a_brown_haired_character():
    """颜色守卫不在负面里（P11 实测会反向触发），颜色改由正向 tag 强化。"""
    terms = [t.strip() for t in _hair_guard(
        "32 year old woman, chestnut brown wavy long hair, oval face"
    ).split(",")]
    for color in ("black hair", "brown hair", "blonde hair"):
        assert color not in terms
    assert "short hair" in terms              # 长发角色要挡短发


def test_hair_guard_never_lists_colour_words():
    """负面里出现颜色词（white/brown/blonde…）会反向触发该颜色，一律不许写。"""
    guard = _hair_guard("28-year-old man, short black textured hair, pale cool skin")
    for bad in ("white hair", "silver hair", "gray hair", "brown hair", "blonde hair"):
        assert bad not in guard
    assert "long hair" in guard and "waist-length hair" in guard


def test_hair_tags_puts_danbooru_colour_first():
    """颜色靠正向的 Danbooru tag 强化（black hair），而不是负面排除。"""
    assert _hair_tags("28-year-old man, short black textured hair").startswith("black hair")
    assert "dark hair" in _hair_tags("28-year-old man, short black textured hair")
    assert "short hair" in _hair_tags("28-year-old man, short black textured hair")
    assert _hair_tags("32 year old woman, chestnut brown wavy long hair").startswith("brown hair")
    assert "dark hair" not in _hair_tags("32 year old woman, chestnut brown wavy long hair")
    assert _hair_tags("no hair mentioned here") == ""


def test_hair_guard_for_shoulder_length_character():
    """苏晚是「黑色及肩微卷」→ 挡掉比及肩更长的，但保留「及肩」本身。"""
    terms = [t.strip() for t in _hair_guard(
        "27 years old, female, black shoulder-length wavy hair, almond eyes"
    ).split(",")]
    assert "waist-length hair" in terms
    assert "long hair" in terms       # CLIP 不认 waist-length，靠 long hair 起作用


def test_portrait_prompt_adds_style_and_negative_guard():
    """portrait 的正向要压住项目画风，负向要带上发型守卫。"""
    char = _Char(
        "27 years old, female, black shoulder-length wavy hair, almond eyes, light brown eyes",
        negative="lowres, bad anatomy, watermark",
    )
    out = build_character_image_prompt(char, _Project(), portrait=True)
    assert out["prompt"].startswith("black hair")   # 发色用正向 tag 强化
    assert "anime screencap" in out["prompt"]        # 画风强化
    assert "clean lineart" not in out["prompt"]      # 太强会出黑白线稿
    assert "photorealistic" in out["negative"]       # 挡写实/厚涂
    assert "long hair" in out["negative"]            # 发型长度守卫
    assert "lowres" in out["negative"]              # 角色自己的负面词保留
    assert "full body" in out["negative"]            # 参考像要上半身，别出全身


def test_portrait_keeps_chinese_negative_out_but_adds_english_ones():
    """中文负面词照旧被丢弃，但英文守卫必须补上（不能因为中文就什么都不给模型）。"""
    char = _Char(
        "28-year-old man, short black textured hair",
        negative="女性化, 长发, 彩色头发, 胡须",
    )
    out = build_character_image_prompt(char, _Project(), portrait=True)
    assert "女性化" not in out["negative"]
    assert "long hair" in out["negative"]
    assert out["prompt"].startswith("black hair")
