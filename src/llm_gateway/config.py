"""网关配置与多上游路由配置加载。

- 环境变量 / .env：通过 pydantic-settings 读取全局运行参数（端口、默认上游 Key、重试与熔断参数）。
- models.yaml（可选）：配置多个上游提供商（providers）和逻辑模型的 Fallback 链（models）。
  如果没有提供 models.yaml，则自动用 .env 里的默认上游构造一份单上游配置，完全兼容 M1。
"""

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（config.py 位于 src/llm_gateway/ 下，往上两级就是根目录）。
# 用绝对路径定位 .env 和 models.yaml，这样无论从哪个目录启动网关，都能读到配置。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProviderConfig(BaseModel):
    """单个上游模型服务商配置。"""

    name: str
    base_url: str
    api_key: SecretStr
    connect_timeout: float = 5.0
    read_timeout: float = 120.0
    enabled: bool = True


class ModelTarget(BaseModel):
    """Fallback 链上的一个候选目标：由哪个 provider 提供、对应上游的哪个模型名。"""

    provider: str
    model: str


class ClientKeyConfig(BaseModel):
    """网关分发给业务方/租户的虚拟 API Key 配置（M3）。"""

    key: SecretStr
    name: str = "anonymous"
    rpm_limit: int = Field(default=60, ge=1)
    token_quota: int = Field(default=100_000, ge=1)
    allowed_models: list[str] = Field(default_factory=list)
    enabled: bool = True


class RoutingConfig(BaseModel):
    """多上游与模型路由配置。"""

    providers: dict[str, ProviderConfig]
    models: dict[str, list[ModelTarget]] = Field(default_factory=dict)
    default_provider: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 默认单上游配置（M1 兼容；也可在 models.yaml 中被环境变量引用）
    upstream_base_url: str = "https://api.siliconflow.cn/v1"
    upstream_api_key: SecretStr = SecretStr("")

    # 可选的多上游 YAML 配置文件路径
    models_config_path: Path | None = None

    # 超时（秒）
    connect_timeout: float = 5.0
    read_timeout: float = 120.0
    # 是否自动给流式请求附加 stream_options.include_usage（兼容旧版上游时可设为 False）
    inject_stream_usage: bool = True

    # M2 重试参数（针对单个上游的临时故障）
    max_retries: int = 2
    retry_base_delay: float = 0.5
    retry_max_delay: float = 4.0

    # M2 熔断器参数（按 provider 维度统计）
    cb_failure_threshold: int = 3
    cb_recovery_timeout: float = 30.0
    cb_half_open_max_calls: int = 1

    # M3 访问控制、限流与 Token 配额参数
    auth_enabled: bool = False
    keys_config_path: Path | None = None
    redis_url: str | None = None  # 例如 redis://127.0.0.1:6379/0；为空时自动使用内存限流器
    quota_window_seconds: int = 86_400  # Token 配额统计窗口（默认 24 小时）

    # M4 缓存参数（L1 精确缓存 + L2 语义缓存）
    cache_enabled: bool = False
    cache_semantic_enabled: bool = True
    cache_similarity_threshold: float = 0.90
    cache_ttl_seconds: float = 3600.0
    cache_max_entries: int = 1000
    cache_max_temperature: float = 0.7
    # 可选：指定上游 Embedding 模型（如 BAAI/bge-m3）；为空时使用内置轻量本地向量化器
    cache_embedding_model: str | None = None

    # M5 智能路由参数（当客户端请求 model="auto" 时，按复杂度动态分流）
    smart_route_alias: str = "auto"
    smart_route_simple_model: str = "Qwen/Qwen2.5-7B-Instruct"
    smart_route_medium_model: str = "Qwen/Qwen2.5-7B-Instruct"
    smart_route_complex_model: str = "deepseek-ai/DeepSeek-V3"
    smart_route_simple_threshold: float = 0.35
    smart_route_complex_threshold: float = 0.65

    # 控制面管理接口与 SQLite 持久化配置
    admin_token: SecretStr = SecretStr("dev-admin-token")
    db_path: str = str(PROJECT_ROOT / "data" / "gateway.db")

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"


def load_routing_config(settings: Settings) -> RoutingConfig:
    """加载多上游路由配置；若无 models.yaml，则退回到 .env 中的单上游配置。"""
    config_path = settings.models_config_path
    if config_path is None:
        default_yaml = PROJECT_ROOT / "models.yaml"
        if default_yaml.exists():
            config_path = default_yaml

    if config_path is not None and config_path.exists():
        return _parse_routing_yaml(config_path, settings)

    # 回退到单上游配置（完全兼容 M1）
    api_key = settings.upstream_api_key.get_secret_value()
    if not api_key:
        raise ValueError(
            "未配置上游 API Key：请在 .env 中设置 GATEWAY_UPSTREAM_API_KEY，或提供 models.yaml"
        )
    return RoutingConfig(
        providers={
            "default": ProviderConfig(
                name="default",
                base_url=settings.upstream_base_url,
                api_key=settings.upstream_api_key,
                connect_timeout=settings.connect_timeout,
                read_timeout=settings.read_timeout,
            )
        },
        models={},
        default_provider="default",
    )


def _parse_routing_yaml(path: Path, settings: Settings) -> RoutingConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    providers: dict[str, ProviderConfig] = {}

    for name, item in (raw.get("providers") or {}).items():
        if not item.get("enabled", True):
            continue
        api_key = _resolve_api_key(item, settings)
        providers[name] = ProviderConfig(
            name=name,
            base_url=item["base_url"],
            api_key=SecretStr(api_key),
            connect_timeout=float(item.get("connect_timeout", settings.connect_timeout)),
            read_timeout=float(item.get("read_timeout", settings.read_timeout)),
            enabled=True,
        )

    models: dict[str, list[ModelTarget]] = {}
    for alias, spec in (raw.get("models") or {}).items():
        targets = [
            ModelTarget(provider=t["provider"], model=t["model"])
            for t in (spec.get("targets") or [])
            if t["provider"] in providers
        ]
        if targets:
            models[alias] = targets

    default_provider = raw.get("default_provider")
    if default_provider not in providers:
        default_provider = next(iter(providers), None)

    return RoutingConfig(
        providers=providers,
        models=models,
        default_provider=default_provider,
    )


def _resolve_api_key(item: dict, settings: Settings) -> str:
    """支持在 YAML 中写 api_key_env（推荐）或直接写 api_key（如本地 Ollama）。"""
    env_name = item.get("api_key_env")
    if env_name:
        if env_name == "GATEWAY_UPSTREAM_API_KEY" and settings.upstream_api_key.get_secret_value():
            return settings.upstream_api_key.get_secret_value()
        return os.getenv(env_name, "")
    return str(item.get("api_key", ""))


def load_client_keys(settings: Settings) -> list[ClientKeyConfig]:
    """加载 M3 多租户虚拟 API Key 列表（从 keys.yaml 读取）。"""
    config_path = settings.keys_config_path
    if config_path is None:
        default_yaml = PROJECT_ROOT / "keys.yaml"
        if default_yaml.exists():
            config_path = default_yaml

    if config_path is None or not config_path.exists():
        return []

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return [
        ClientKeyConfig(
            key=SecretStr(str(item["key"])),
            name=str(item.get("name", "unnamed")),
            rpm_limit=int(item.get("rpm_limit", 60)),
            token_quota=int(item.get("token_quota", 100_000)),
            allowed_models=list(item.get("allowed_models") or []),
            enabled=bool(item.get("enabled", True)),
        )
        for item in (raw.get("keys") or [])
    ]


@lru_cache
def get_settings() -> Settings:
    """读取配置（只读一次，之后复用同一个对象）。"""
    return Settings()
