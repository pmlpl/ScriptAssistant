"""应用配置。事实源：.env（不入库），本文件只定义键与默认值。"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # MySQL（异步驱动 asyncmy）
    database_url: str = (
        "mysql+asyncmy://root:123456@127.0.0.1:3306/script_assistant?charset=utf8mb4"
    )

    # LLM（OpenAI 兼容）
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    # 上下文窗口（tokens）：前端占用环用；设置页可按模型改
    llm_context_window: int = 1_000_000

    # P7 联网检索（与对话模型解耦，换供应商只改这里/设置页）
    # kind: auto（DeepSeek 域自动启用 tools 接口，其余关闭）| deepseek_tools | off
    search_kind: str = "auto"
    search_base_url: str = ""  # 留空 = 复用 llm_base_url
    search_api_key: str = ""   # 留空 = 复用 llm_api_key

    # 服务
    app_host: str = "0.0.0.0"
    app_port: int = 8800

    # P3 ComfyUI 对接（官方内置 HTTP API，无需插件）
    comfyui_base_url: str = "http://127.0.0.1:8188"
    comfyui_timeout: float = 600.0  # 单次出图（提交+轮询）最长等待
    # 工坊下载模型的目标目录（ComfyUI 的 models/）；留空则下载功能返回明确提示
    comfyui_models_dir: str = ""
    # P7：ComfyUI 安装目录（含 custom_nodes 与 .venv）；留空则「装节点包」返回明确提示
    comfyui_dir: str = ""
    # 模型下载源：HF 官方直连在国内超时，默认走镜像
    hf_endpoint: str = "https://hf-mirror.com"
    # 节点包克隆源：GitHub 直连在国内超时，留空则直连；填 https://gh-proxy.com 这类前缀走镜像
    github_mirror: str = ""
    # Civitai 部分资源需要 token，向用户索取后填入
    civitai_token: str = ""


settings = Settings()
