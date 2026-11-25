"""网关配置。

使用 pydantic-settings：配置项自动从环境变量或 .env 文件读取，并做类型校验。
所有环境变量都以 GATEWAY_ 开头，例如 upstream_api_key 对应 GATEWAY_UPSTREAM_API_KEY。
"""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（config.py 位于 src/llm_gateway/ 下，往上两级就是根目录）。
# 用绝对路径定位 .env，这样无论从哪个目录启动网关，都能读到配置。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 上游模型服务（M1 只有一个上游，M2 会扩展成多个）
    upstream_base_url: str = "https://api.siliconflow.cn/v1"
    # SecretStr：打印或写日志时显示为 '**********'，防止 Key 意外泄露
    upstream_api_key: SecretStr

    # 超时（秒）
    connect_timeout: float = 5.0
    read_timeout: float = 120.0

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """读取配置（只读一次，之后复用同一个对象）。"""
    return Settings()  # type: ignore[call-arg]  # 必填项从环境变量读取
