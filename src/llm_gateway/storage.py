"""SQLite 持久化存储层：保存上游渠道、逻辑模型路由、虚拟 API Key 与调用审计日志。

设计要点：
1. 仅依赖 Python 标准库 sqlite3，零外部数据库安装成本，开箱即用；
2. 生产默认保存在 data/gateway.db；单元测试可传 ":memory:" 实现零磁盘 IO 隔离测试；
3. 首次启动数据库为空时，自动从 .env / models.yaml / keys.yaml 同步初始种子数据，
   之后通过 /admin/* 接口做的所有修改都持久化在数据库中，重启不丢失。
"""

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from llm_gateway.config import ClientKeyConfig, ModelTarget, ProviderConfig, RoutingConfig


def _hash_key_id(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


class GatewayStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS providers (
                    name TEXT PRIMARY KEY,
                    base_url TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    connect_timeout REAL NOT NULL DEFAULT 5.0,
                    read_timeout REAL NOT NULL DEFAULT 120.0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_routes (
                    alias TEXT PRIMARY KEY,
                    targets_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS api_keys (
                    key_id TEXT PRIMARY KEY,
                    raw_key TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    rpm_limit INTEGER NOT NULL DEFAULT 60,
                    token_quota INTEGER NOT NULL DEFAULT 100000,
                    allowed_models_json TEXT NOT NULL DEFAULT '[]',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    key_id TEXT NOT NULL DEFAULT '',
                    key_name TEXT NOT NULL DEFAULT 'anonymous',
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    stream INTEGER NOT NULL DEFAULT 0,
                    status_code INTEGER NOT NULL,
                    cache_status TEXT NOT NULL DEFAULT 'DISABLED',
                    route_tier TEXT NOT NULL DEFAULT '',
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0
                );
                """
            )

    def seed_from_config(
        self,
        routing: RoutingConfig,
        client_keys: list[ClientKeyConfig],
    ) -> None:
        """若对应表为空，用初始配置文件填充种子数据。"""
        now = time.time()
        with self._lock, self._conn:
            if self._conn.execute("SELECT COUNT(*) FROM providers").fetchone()[0] == 0:
                for cfg in routing.providers.values():
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO providers
                        (name, base_url, api_key, connect_timeout,
                         read_timeout, enabled, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cfg.name,
                            cfg.base_url,
                            cfg.api_key.get_secret_value(),
                            cfg.connect_timeout,
                            cfg.read_timeout,
                            1 if cfg.enabled else 0,
                            now,
                        ),
                    )
            if self._conn.execute("SELECT COUNT(*) FROM model_routes").fetchone()[0] == 0:
                for alias, targets in routing.models.items():
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO model_routes (alias, targets_json, updated_at)
                        VALUES (?, ?, ?)
                        """,
                        (
                            alias,
                            json.dumps([t.model_dump() for t in targets], ensure_ascii=False),
                            now,
                        ),
                    )
            if self._conn.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0] == 0:
                for k in client_keys:
                    raw = k.key.get_secret_value()
                    if not raw:
                        continue
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO api_keys
                        (key_id, raw_key, name, rpm_limit, token_quota,
                         allowed_models_json, enabled, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            _hash_key_id(raw),
                            raw,
                            k.name,
                            k.rpm_limit,
                            k.token_quota,
                            json.dumps(k.allowed_models, ensure_ascii=False),
                            1 if k.enabled else 0,
                            now,
                        ),
                    )

    # --- Providers CRUD ---

    def list_providers(self) -> list[ProviderConfig]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM providers ORDER BY created_at ASC").fetchall()
        return [
            ProviderConfig(
                name=r["name"],
                base_url=r["base_url"],
                api_key=SecretStr(r["api_key"]),
                connect_timeout=float(r["connect_timeout"]),
                read_timeout=float(r["read_timeout"]),
                enabled=bool(r["enabled"]),
            )
            for r in rows
        ]

    def upsert_provider(self, cfg: ProviderConfig) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO providers
                (name, base_url, api_key, connect_timeout, read_timeout, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    base_url = excluded.base_url,
                    api_key = excluded.api_key,
                    connect_timeout = excluded.connect_timeout,
                    read_timeout = excluded.read_timeout,
                    enabled = excluded.enabled
                """,
                (
                    cfg.name,
                    cfg.base_url,
                    cfg.api_key.get_secret_value(),
                    cfg.connect_timeout,
                    cfg.read_timeout,
                    1 if cfg.enabled else 0,
                    time.time(),
                ),
            )

    def delete_provider(self, name: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM providers WHERE name = ?", (name,))
            return cur.rowcount > 0

    # --- Model Routes CRUD ---

    def list_model_routes(self) -> dict[str, list[ModelTarget]]:
        with self._lock:
            rows = self._conn.execute("SELECT alias, targets_json FROM model_routes").fetchall()
        result: dict[str, list[ModelTarget]] = {}
        for r in rows:
            items = json.loads(r["targets_json"])
            result[r["alias"]] = [ModelTarget(**t) for t in items]
        return result

    def upsert_model_route(self, alias: str, targets: list[ModelTarget]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO model_routes (alias, targets_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    targets_json = excluded.targets_json,
                    updated_at = excluded.updated_at
                """,
                (
                    alias,
                    json.dumps([t.model_dump() for t in targets], ensure_ascii=False),
                    time.time(),
                ),
            )

    def delete_model_route(self, alias: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM model_routes WHERE alias = ?", (alias,))
            return cur.rowcount > 0

    # --- Virtual API Keys CRUD ---

    def list_keys(self) -> list[ClientKeyConfig]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM api_keys ORDER BY created_at DESC").fetchall()
        return [
            ClientKeyConfig(
                key=SecretStr(r["raw_key"]),
                name=r["name"],
                rpm_limit=int(r["rpm_limit"]),
                token_quota=int(r["token_quota"]),
                allowed_models=json.loads(r["allowed_models_json"]),
                enabled=bool(r["enabled"]),
            )
            for r in rows
        ]

    def list_keys_public(self) -> list[dict[str, Any]]:
        """返回脱敏后的 Key 列表（只展示 key_id 与前后缀，不返回完整明文 Key）。"""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM api_keys ORDER BY created_at DESC").fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            raw = str(r["raw_key"])
            masked = f"{raw[:6]}...{raw[-4:]}" if len(raw) > 12 else "******"
            items.append(
                {
                    "key_id": r["key_id"],
                    "key_preview": masked,
                    "name": r["name"],
                    "rpm_limit": int(r["rpm_limit"]),
                    "token_quota": int(r["token_quota"]),
                    "allowed_models": json.loads(r["allowed_models_json"]),
                    "enabled": bool(r["enabled"]),
                    "created_at": r["created_at"],
                }
            )
        return items

    def create_key(
        self,
        *,
        name: str,
        rpm_limit: int = 60,
        token_quota: int = 100_000,
        allowed_models: list[str] | None = None,
        custom_key: str | None = None,
    ) -> dict[str, Any]:
        raw_key = custom_key or f"sk-gw-{secrets.token_urlsafe(24)}"
        key_id = _hash_key_id(raw_key)
        allowed = allowed_models or []
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO api_keys
                (key_id, raw_key, name, rpm_limit, token_quota,
                 allowed_models_json, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    key_id,
                    raw_key,
                    name,
                    rpm_limit,
                    token_quota,
                    json.dumps(allowed, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "key_id": key_id,
            "api_key": raw_key,  # 仅在签发时返回一次完整明文
            "name": name,
            "rpm_limit": rpm_limit,
            "token_quota": token_quota,
            "allowed_models": allowed,
            "enabled": True,
            "created_at": now,
        }

    def update_key(
        self,
        key_id: str,
        *,
        name: str | None = None,
        rpm_limit: int | None = None,
        token_quota: int | None = None,
        allowed_models: list[str] | None = None,
        enabled: bool | None = None,
    ) -> bool:
        updates: list[str] = []
        params: list[Any] = []
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        if rpm_limit is not None:
            updates.append("rpm_limit = ?")
            params.append(rpm_limit)
        if token_quota is not None:
            updates.append("token_quota = ?")
            params.append(token_quota)
        if allowed_models is not None:
            updates.append("allowed_models_json = ?")
            params.append(json.dumps(allowed_models, ensure_ascii=False))
        if enabled is not None:
            updates.append("enabled = ?")
            params.append(1 if enabled else 0)
        if not updates:
            return False
        params.append(key_id)
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"UPDATE api_keys SET {', '.join(updates)} WHERE key_id = ?",
                params,
            )
            return cur.rowcount > 0

    def delete_key(self, key_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM api_keys WHERE key_id = ?", (key_id,))
            return cur.rowcount > 0

    # --- Request Audit Logs & Cost Analytics ---

    def record_log(
        self,
        *,
        request_id: str,
        key_id: str,
        key_name: str,
        provider: str,
        model: str,
        stream: bool,
        status_code: int,
        cache_status: str,
        route_tier: str,
        fallback_used: bool,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO request_logs
                (request_id, timestamp, key_id, key_name, provider, model, stream,
                 status_code, cache_status, route_tier, fallback_used, latency_ms,
                 prompt_tokens, completion_tokens, cost_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    time.time(),
                    key_id,
                    key_name,
                    provider,
                    model,
                    1 if stream else 0,
                    status_code,
                    cache_status,
                    route_tier,
                    1 if fallback_used else 0,
                    round(latency_ms, 2),
                    prompt_tokens,
                    completion_tokens,
                    round(cost_usd, 6),
                ),
            )

    def list_logs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def cost_by_tenant(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    key_name,
                    COUNT(*) AS requests,
                    SUM(prompt_tokens) AS prompt_tokens,
                    SUM(completion_tokens) AS completion_tokens,
                    ROUND(SUM(cost_usd), 6) AS cost_usd
                FROM request_logs
                GROUP BY key_name
                ORDER BY cost_usd DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
