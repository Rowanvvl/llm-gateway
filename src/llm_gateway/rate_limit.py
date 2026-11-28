"""令牌桶限流（RPM）与 Token 配额管理（M3）。

提供两种后端实现（同一套接口，按配置自动切换）：
1. RedisRateLimiter：生产环境使用，通过 Redis Lua 脚本把“补充令牌 → 判断 → 扣减”做成
   原子操作，避免多实例并发下的竞态条件；同时内置 Fail-Open 容错（Redis 异常时放行并告警）。
2. InMemoryRateLimiter：本地开发/单元测试使用，零外部依赖，支持注入假时钟（FakeClock）毫秒级验证。
"""

import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("llm_gateway.rate_limit")

# Redis 原子令牌桶 Lua 脚本：
# KEYS[1] = 桶的 Redis Key（Hash，包含 tokens 和 last_refill 两个字段）
# ARGV[1] = capacity（桶容量，即每分钟最大突发请求数 = rpm_limit）
# ARGV[2] = refill_rate（每秒补充令牌数 = rpm_limit / 60.0）
# ARGV[3] = now（当前时间戳，秒）
# ARGV[4] = requested（本次消耗令牌数，通常为 1）
# ARGV[5] = ttl（Key 过期时间，秒）
# 返回：{allowed(0或1), remaining(整数), reset_after_seconds(字符串浮点)}
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call("HMGET", key, "tokens", "last_refill")
local tokens = tonumber(data[1])
local last_refill = tonumber(data[2])

if tokens == nil then
    tokens = capacity
    last_refill = now
else
    local elapsed = math.max(0, now - last_refill)
    tokens = math.min(capacity, tokens + elapsed * refill_rate)
    last_refill = now
end

local allowed = 0
local reset_after = 0
if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    reset_after = (requested - tokens) / refill_rate
end

redis.call("HSET", key, "tokens", tokens, "last_refill", last_refill)
redis.call("EXPIRE", key, ttl)

return {allowed, math.floor(tokens), tostring(reset_after)}
"""

# Redis 原子 Token 配额累加 Lua 脚本：首次写入时同时设置窗口过期时间，防止 Key 永不过期
TOKEN_QUOTA_ADD_LUA = """
local key = KEYS[1]
local delta = tonumber(ARGV[1])
local window = tonumber(ARGV[2])

local current = redis.call("INCRBY", key, delta)
if current == delta then
    redis.call("EXPIRE", key, window)
end
return current
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float


@dataclass(frozen=True)
class TokenQuotaStatus:
    limit: int
    used: int
    remaining: int

    @property
    def exceeded(self) -> bool:
        return self.used >= self.limit


class RateLimiter(ABC):
    @abstractmethod
    async def consume_request(self, key_id: str, rpm_limit: int) -> RateLimitDecision:
        """尝试从令牌桶中扣减 1 个请求令牌。"""

    @abstractmethod
    async def check_token_quota(self, key_id: str, token_quota: int) -> TokenQuotaStatus:
        """查询当前窗口内的 Token 配额使用情况。"""

    @abstractmethod
    async def record_tokens(self, key_id: str, tokens: int, token_quota: int) -> TokenQuotaStatus:
        """请求结束后记账实际消耗的 Token 数。"""

    async def aclose(self) -> None:
        return None


class InMemoryRateLimiter(RateLimiter):
    """单机内存版令牌桶与 Token 配额统计（适合单实例开发与单元测试）。"""

    def __init__(
        self,
        *,
        quota_window_seconds: int = 86_400,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._quota_window = quota_window_seconds
        self._clock = clock
        # key_id -> (tokens, last_refill_time)
        self._buckets: dict[str, tuple[float, float]] = {}
        # key_id -> (used_tokens, window_started_at)
        self._quotas: dict[str, tuple[int, float]] = {}

    async def consume_request(self, key_id: str, rpm_limit: int) -> RateLimitDecision:
        now = self._clock()
        capacity = float(rpm_limit)
        refill_rate = capacity / 60.0

        tokens, last_refill = self._buckets.get(key_id, (capacity, now))
        elapsed = max(0.0, now - last_refill)
        tokens = min(capacity, tokens + elapsed * refill_rate)

        if tokens >= 1.0:
            tokens -= 1.0
            allowed = True
            reset_after = 0.0
        else:
            allowed = False
            reset_after = (1.0 - tokens) / refill_rate

        self._buckets[key_id] = (tokens, now)
        return RateLimitDecision(
            allowed=allowed,
            limit=rpm_limit,
            remaining=max(0, math.floor(tokens)),
            reset_after_seconds=round(reset_after, 2),
        )

    async def check_token_quota(self, key_id: str, token_quota: int) -> TokenQuotaStatus:
        used = self._current_used_tokens(key_id)
        return TokenQuotaStatus(
            limit=token_quota,
            used=used,
            remaining=max(0, token_quota - used),
        )

    async def record_tokens(self, key_id: str, tokens: int, token_quota: int) -> TokenQuotaStatus:
        now = self._clock()
        used = self._current_used_tokens(key_id)
        if tokens > 0:
            _, started_at = self._quotas.get(key_id, (0, now))
            if (now - started_at) >= self._quota_window:
                started_at = now
            used += tokens
            self._quotas[key_id] = (used, started_at)
        return TokenQuotaStatus(
            limit=token_quota,
            used=used,
            remaining=max(0, token_quota - used),
        )

    def _current_used_tokens(self, key_id: str) -> int:
        entry = self._quotas.get(key_id)
        if entry is None:
            return 0
        used, started_at = entry
        if (self._clock() - started_at) >= self._quota_window:
            self._quotas.pop(key_id, None)
            return 0
        return used


class RedisRateLimiter(RateLimiter):
    """基于 Redis + Lua 原子脚本的分布式令牌桶与 Token 配额实现。"""

    def __init__(
        self,
        redis_url: str,
        *,
        quota_window_seconds: int = 86_400,
        key_prefix: str = "llm_gw",
    ) -> None:
        self._redis = Redis.from_url(redis_url, decode_responses=True)
        self._quota_window = quota_window_seconds
        self._prefix = key_prefix
        self._bucket_script = self._redis.register_script(TOKEN_BUCKET_LUA)
        self._quota_script = self._redis.register_script(TOKEN_QUOTA_ADD_LUA)

    async def consume_request(self, key_id: str, rpm_limit: int) -> RateLimitDecision:
        redis_key = f"{self._prefix}:rl:{key_id}"
        refill_rate = rpm_limit / 60.0
        now = time.time()
        ttl = max(120, int(math.ceil(60.0 * 2)))
        try:
            allowed_int, remaining, reset_str = await self._bucket_script(
                keys=[redis_key],
                args=[rpm_limit, refill_rate, now, 1, ttl],
            )
            return RateLimitDecision(
                allowed=bool(int(allowed_int)),
                limit=rpm_limit,
                remaining=max(0, int(remaining)),
                reset_after_seconds=round(float(reset_str), 2),
            )
        except RedisError as exc:
            # Fail-Open：Redis 故障时放行请求并告警，避免限流组件拖垮网关主链路
            logger.warning("Redis 限流检查失败，已降级放行（Fail-Open）：%r", exc)
            return RateLimitDecision(
                allowed=True,
                limit=rpm_limit,
                remaining=rpm_limit,
                reset_after_seconds=0.0,
            )

    async def check_token_quota(self, key_id: str, token_quota: int) -> TokenQuotaStatus:
        redis_key = f"{self._prefix}:quota:{key_id}"
        try:
            raw = await self._redis.get(redis_key)
            used = int(raw) if raw is not None else 0
        except RedisError as exc:
            logger.warning("Redis 配额查询失败，已降级放行：%r", exc)
            used = 0
        return TokenQuotaStatus(
            limit=token_quota,
            used=used,
            remaining=max(0, token_quota - used),
        )

    async def record_tokens(self, key_id: str, tokens: int, token_quota: int) -> TokenQuotaStatus:
        if tokens <= 0:
            return await self.check_token_quota(key_id, token_quota)
        redis_key = f"{self._prefix}:quota:{key_id}"
        try:
            used = int(
                await self._quota_script(
                    keys=[redis_key],
                    args=[tokens, self._quota_window],
                )
            )
        except RedisError as exc:
            logger.warning("Redis Token 记账失败：%r", exc)
            used = 0
        return TokenQuotaStatus(
            limit=token_quota,
            used=used,
            remaining=max(0, token_quota - used),
        )

    async def aclose(self) -> None:
        await self._redis.aclose()


def rate_limit_headers(
    decision: RateLimitDecision | None,
    quota: TokenQuotaStatus | None,
) -> dict[str, str]:
    """生成大厂规范的 X-RateLimit-* 响应头。"""
    headers: dict[str, str] = {}
    if decision is not None:
        headers["X-RateLimit-Limit-Requests"] = str(decision.limit)
        headers["X-RateLimit-Remaining-Requests"] = str(decision.remaining)
        if decision.reset_after_seconds > 0:
            headers["X-RateLimit-Reset-Requests"] = f"{decision.reset_after_seconds}s"
    if quota is not None:
        headers["X-RateLimit-Limit-Tokens"] = str(quota.limit)
        headers["X-RateLimit-Remaining-Tokens"] = str(quota.remaining)
    return headers
