"""带指数退避与随机抖动（Exponential Backoff + Jitter）的异步重试。

为什么要加随机抖动（Jitter）？
如果 100 个请求同时遭遇上游 503，大家都在精确的 0.5s、1.0s、2.0s 同时重试，
就会在下一秒形成“重试风暴”（Thundering Herd），把刚缓过来的上游再次打挂。
加上一点随机抖动可以把重试请求在时间轴上打散。
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from llm_gateway.errors import GatewayError

logger = logging.getLogger("llm_gateway.retry")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_delay: float = 0.5
    max_delay: float = 4.0
    jitter_ratio: float = 0.25

    def compute_delay(self, attempt: int) -> float:
        """计算第 attempt 次重试（从 0 开始）前需要等待的秒数。"""
        raw = min(self.max_delay, self.base_delay * (2**attempt))
        if self.jitter_ratio <= 0 or raw <= 0:
            return raw
        jitter = random.uniform(0, raw * self.jitter_ratio)
        return raw + jitter


async def execute_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    label: str = "",
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[T, int]:
    """执行异步操作；仅对 retryable=True 的 GatewayError 进行指数退避重试。

    返回 (结果, 实际执行总次数)。
    """
    attempts = 0
    while True:
        attempts += 1
        try:
            result = await operation()
            return result, attempts
        except GatewayError as exc:
            if not exc.retryable or attempts > policy.max_retries:
                raise
            delay = policy.compute_delay(attempts - 1)
            logger.warning(
                "请求失败准备重试 target=%s 第%d次尝试 原因=%s 等待=%.2fs",
                label,
                attempts,
                exc.error_type,
                delay,
            )
            await sleep(delay)
