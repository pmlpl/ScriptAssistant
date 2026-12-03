"""API 请求/响应契约（docs/04-接口文档.md 的 Pydantic 快照）。"""
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


# ---- POST /projects ----
class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    idea: str = Field(min_length=1)
    style_config: dict | None = None


class ProjectOut(BaseModel):
    id: int
    name: str
    idea: str
    style_config: dict | None
    status: str

    model_config = {"from_attributes": True}


# ---- expand ----
class ExpandRequest(BaseModel):
    """body 可省略。P4.4 起 idea 成为扩写输入并覆盖 project.idea；
    use_reference=True 为「修订上一版」（上一版全文 + 角色锚点 + idea 作修改要求）。"""
    idea: str | None = Field(default=None, max_length=20000)
    use_reference: bool = False


# ---- P4.4 意图路由 ----
class IntentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


# ---- P4.6 对话问答 ----
class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text 不能为空")
        return v


# ---- P4.4 设置页 ----
class ProjectPatch(BaseModel):
    """部分更新：只传要改的字段。style_config 整体替换（前端回传完整对象）。"""
    name: str | None = Field(default=None, min_length=1, max_length=128)
    style_config: dict | None = None


# ---- expand SSE 事件体 ----
class ExpandDonePayload(BaseModel):
    script_version_id: int
    version: int
    length: int


# ---- split ----
class ShotOut(BaseModel):
    id: int
    seq: int
    image_desc: str
    dialogue: str
    emotion: str
    shot_size: str
    camera_move: str
    duration_sec: int
    transition: str
    sfx: str
    image_prompt_en: str
    prompt: str
    status: str
    asset_id: int | None = None
    asset_url: str | None = None

    model_config = {"from_attributes": True}


class SceneOut(BaseModel):
    id: int
    seq: int
    title: str
    summary: str
    visual_prompt: str
    shots: list[ShotOut]

    model_config = {"from_attributes": True}


class SplitResponse(BaseModel):
    scenes: list[SceneOut]


# ---- storyboard ----
class StoryboardResponse(BaseModel):
    project_id: int
    status: str
    scene_count: int
    shot_count: int
    scenes: list[SceneOut]


# ---- P2 角色链路 ----
class ClarifyRequest(BaseModel):
    topic: str = Field(min_length=1)  # script / character:{id} / shot:{id}
    answer: str | None = None


class CharacterOut(BaseModel):
    id: int
    name: str
    bio: str
    anchor: str
    props: list | None
    appearance_prompt: str
    negative_prompt: str
    ref_asset_id: int | None = None  # P3：角色卡基准图（assets.id）

    model_config = {"from_attributes": True}


class CharacterListResponse(BaseModel):
    characters: list[CharacterOut]


class CharacterPromptOut(BaseModel):
    appearance_prompt: str
    negative: str


# ---- P3 出图 ----
class GenerateRequest(BaseModel):
    seed: int | None = Field(default=None, ge=0)  # 不传则随机；重抽传新 seed 或不传
    dry_run: bool = Field(default=False)  # True：不提交 ComfyUI，返回填好提示词的 API 工作流
    character_ids: list[int] | None = None  # 仅镜头：涉及角色；缺省按名字匹配
    template: str | None = Field(default=None)  # 指定模板名；缺省 character / shot


class AssetOut(BaseModel):
    id: int
    project_id: int
    kind: str
    ref_id: int | None
    file_path: str
    url: str = ""
    prompt: str
    negative_prompt: str
    seed: int | None
    template_name: str
    meta: dict | None
    created_at: datetime

    model_config = {"from_attributes": True}


class AssetListResponse(BaseModel):
    assets: list[AssetOut]


class CharacterRefRequest(BaseModel):
    asset_id: int


# ---- P4 批量出图 ----
class BatchGenerateRequest(BaseModel):
    scope: str = Field(pattern="^(scene|project)$")  # 整场景 / 整项目
    scene_id: int | None = None  # scope=scene 时必填
    force: bool = False  # True：已 generated 的镜头也重抽（旧图保留语义不变）


# ---- P4.3 对话消息 ----
class ChatMessageCreate(BaseModel):
    """前端本地消息补录（闲聊守门 / 待确认 / 客户端错误）。kind 与库内取值一致。
    meta 用于刷新后恢复待办态：{topic: "confirm:expand|confirm:revise|choice", idea, ...}。"""
    role: str = Field(pattern="^(user|assistant|system)$")
    kind: str = Field(default="", pattern="^(done|ask|error|warn)?$")
    text: str = Field(min_length=1, max_length=20000)
    meta: dict | None = None


class ChatMessageOut(BaseModel):
    id: int
    project_id: int
    role: str
    kind: str
    text: str
    meta: dict | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ChatMessageListResponse(BaseModel):
    messages: list[ChatMessageOut]
