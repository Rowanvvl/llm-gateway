"""熔断器（Circuit Breaker）：防止故障上游持续拖慢整个网关。

标准三态状态机：
- CLOSED（闭合，正常）：所有请求正常放行；若连续失败次数达到 failure_threshold，转为 OPEN。
- OPEN（断开，熔断）：冷却期（recovery_timeout）内直接拒绝请求（快速失败），
  让路由器零等待切换到备用上游；冷却期一过，转为 HALF_OPEN。
- HALF_OPEN（半开，试探）：仅放行少量探测请求（half_open_max_calls，防止恢复瞬间涌入海量流量）；
  探测成功 → 恢复 CLOSED；探测失败 → 重新进入 OPEN 并重新计时。
"""

import logging
import time
from collections.abc import Callable
from enum import StrEnum

logger = logging.getLogger("llm_gateway.circuit_breaker")


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """按单个上游（provider）维护的轻量级熔断器。"""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0

    @property
    def state(self) -> CircuitState:
        """查看当前状态（如果 OPEN 已过冷却期，视为 HALF_OPEN）。"""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.recovery_timeout
        ):
            return CircuitState.HALF_OPEN
        return self._state

    def allow_request(self) -> bool:
        """判断本次请求是否允许发往该上游。"""
        current = self.state
        if current == CircuitState.CLOSED:
            return True

        if current == CircuitState.OPEN:
            return False

        # HALF_OPEN：从 OPEN 首次进入时重置探测计数
        if self._state == CircuitState.OPEN:
            self._state = CircuitState.HALF_OPEN
            self._half_open_in_flight = 0
            logger.info("熔断器进入半开探测态 provider=%s", self.name)

        if self._half_open_in_flight < self.half_open_max_calls:
            self._half_open_in_flight += 1
            return True
        return False

    def record_success(self) -> None:
        """请求成功：清零连续失败计数；若处于半开态，则恢复为闭合态。"""
        if self._state != CircuitState.CLOSED:
            logger.info("熔断器恢复闭合态 provider=%s", self.name)
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = None
        self._half_open_in_flight = 0

    def record_failure(self) -> None:
        """上游系统级失败：累加失败次数；半开探测失败或达到阈值时打开熔断器。"""
        if self._state == CircuitState.HALF_OPEN:
            self._trip("半开探测失败")
            return

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._trip(f"连续失败 {self._consecutive_failures} 次")

    def _trip(self, reason: str) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._half_open_in_flight = 0
        logger.warning(
            "熔断器触发断开 provider=%s 原因=%s 冷却时间=%.1fs",
            self.name,
            reason,
            self.recovery_timeout,
        )

    def snapshot(self) -> dict:
        """导出当前状态快照，用于 /health/upstreams 观测。"""
        current = self.state
        retry_after = 0.0
        if current == CircuitState.OPEN and self._opened_at is not None:
            retry_after = max(0.0, self.recovery_timeout - (self._clock() - self._opened_at))
        return {
            "state": current.value,
            "consecutive_failures": self._consecutive_failures,
            "failure_threshold": self.failure_threshold,
            "retry_after_seconds": round(retry_after, 2),
        }
