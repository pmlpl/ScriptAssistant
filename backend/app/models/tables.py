"""库表定义（事实源，docs/02-数据库设计.md 是本文件的说明快照）。

9 表：projects / script_versions / scenes / shots / characters / assets / clarify_sessions / chat_messages / app_settings
P1 只使用 projects / script_versions / scenes / shots，其余表随结构一并建好（P2/P3/P4 使用）。
"""
from datetime import datetime

from sqlalchemy import JSON, BigInteger, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# 主键自增类型：MySQL 用 BIGINT，SQLite（仅测试用）用 INTEGER
IdType = BigInteger().with_variant(Integer, "sqlite")


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128))
    idea: Mapped[str] = mapped_column(Text)
    style_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="draft")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    script_versions: Mapped[list["ScriptVersion"]] = relationship(back_populates="project")
    scenes: Mapped[list["Scene"]] = relationship(back_populates="project")


class ScriptVersion(Base):
    __tablename__ = "script_versions"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("projects.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    project: Mapped[Project] = relationship(back_populates="script_versions")


class Scene(Base):
    __tablename__ = "scenes"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("projects.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(128))
    summary: Mapped[str] = mapped_column(Text, default="")
    # P2：场景资产提示词（空间/天气/光线/色调/标志性道具），同场景环境锚点逐字一致
    visual_prompt: Mapped[str] = mapped_column(Text, default="")

    project: Mapped[Project] = relationship(back_populates="scenes")
    shots: Mapped[list["Shot"]] = relationship(
        back_populates="scene", cascade="all, delete-orphan", order_by="Shot.seq"
    )


class Shot(Base):
    __tablename__ = "shots"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    scene_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("scenes.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    image_desc: Mapped[str] = mapped_column(Text, default="")
    dialogue: Mapped[str] = mapped_column(Text, default="")
    emotion: Mapped[str] = mapped_column(String(64), default="")
    # P2：分镜执行字段（docs/08 调研）
    shot_size: Mapped[str] = mapped_column(String(32), default="")  # 景别
    camera_move: Mapped[str] = mapped_column(String(32), default="")  # 运镜
    duration_sec: Mapped[int] = mapped_column(Integer, default=4)  # 时长 3-5s
    transition: Mapped[str] = mapped_column(String(32), default="")  # 转场
    sfx: Mapped[str] = mapped_column(String(64), default="")  # 音效标记
    # P3：split 时 LLM 顺带产出的英文出图 tag（零额外调用；同场景环境 tag 逐字复用）
    image_prompt_en: Mapped[str] = mapped_column(Text, default="")
    prompt: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default="pending")

    scene: Mapped[Scene] = relationship(back_populates="shots")


class Character(Base):
    __tablename__ = "characters"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("projects.id"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    bio: Mapped[str] = mapped_column(Text, default="")
    # P2：角色锚点串（复用不改写）+ 随身道具 JSON
    anchor: Mapped[str] = mapped_column(Text, default="")
    props: Mapped[list | None] = mapped_column(JSON, nullable=True)
    appearance_prompt: Mapped[str] = mapped_column(Text, default="")
    negative_prompt: Mapped[str] = mapped_column(Text, default="")  # P2 批2：负面提示词
    ref_asset_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("assets.id"), nullable=True
    )
    # P8：专供 IP-Adapter 的单人参考图（三视图定稿稿会让模型学到白底和拼贴排版）
    portrait_asset_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("assets.id"), nullable=True
    )


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("projects.id"), index=True)
    kind: Mapped[str] = mapped_column(String(32))  # character / shot
    ref_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    file_path: Mapped[str] = mapped_column(String(512))
    prompt: Mapped[str] = mapped_column(Text, default="")
    seed: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # P3：复现信息（负向 / 所用模板 / 尺寸与采样参数 / ComfyUI prompt_id）
    negative_prompt: Mapped[str] = mapped_column(Text, default="")
    template_name: Mapped[str] = mapped_column(String(64), default="")
    meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ClarifySession(Base):
    __tablename__ = "clarify_sessions"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("projects.id"), index=True)
    topic: Mapped[str] = mapped_column(String(64))  # script / character:{id} / shot:{id}
    qa: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{q, a, answered_at}]
    status: Mapped[str] = mapped_column(String(32), default="open")  # open / done


class AppSetting(Base):
    """全局应用设置（P4.5）：单行 key-value；LLM 配置存 key='llm'。

    value 为 JSON：{base_url, api_key, model, context_window}，只存用户显式保存的字段，
    缺失字段继续走 .env 兜底（见 services/llm_settings.py）。
    """

    __tablename__ = "app_settings"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(64), unique=True)
    value: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Workflow(Base):
    """P5.1 工作流资产：一份可启用/复用/复制的出图工作流（结构 + 参数）。

    project_id  NULL = 全局资产；非空 = 项目私有（同 kind+mode 覆盖全局）。
    spec        结构级规格（DecisionSpec：模型/尺寸/采样/放大/区域…）
    graph       带占位符的节点图，由 builder 确定性渲染（不手搓）
    mode        txt2img / hires / hires_regions
    status      draft / active —— 同一 (project_id, kind, mode) 只允许一份 active
    sample_file 最近一次样图（data/forge_samples 下的文件名）
    """

    __tablename__ = "workflows"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("projects.id"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32))  # character / shot
    mode: Mapped[str] = mapped_column(String(32), default="txt2img")
    spec: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    graph: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    default_negative: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="draft")
    source: Mapped[str] = mapped_column(String(16), default="rule")  # rule / llm / manual
    version: Mapped[int] = mapped_column(Integer, default=1)
    sample_file: Mapped[str] = mapped_column(String(255), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class ChatMessage(Base):
    """P4.3 对话消息日志（append-only）：对话气泡的唯一事实源，刷新/重启后由 GET 回放。

    role  user / assistant / system
    kind  ""（普通） / done / ask（澄清提问） / error / warn —— 只存定型后的消息，瞬态不落库
    meta  结构化信息（version/length/usage/topic/label…），展示文案由前端按 meta 派生
    """
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(IdType, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("projects.id"), index=True)
    role: Mapped[str] = mapped_column(String(16))
    kind: Mapped[str] = mapped_column(String(16), default="")
    text: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
