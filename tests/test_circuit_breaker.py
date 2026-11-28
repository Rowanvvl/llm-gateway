"""熔断器状态机单元测试（使用假时钟，无需真实等待）。"""

from llm_gateway.circuit_breaker import CircuitBreaker, CircuitState


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_closed_to_open_after_threshold_failures():
    clock = FakeClock()
    cb = CircuitBreaker("primary", failure_threshold=3, recovery_timeout=30.0, clock=clock)

    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True

    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    # 达到连续失败阈值 3 次 → 触发熔断 OPEN
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False


def test_success_resets_consecutive_failures():
    clock = FakeClock()
    cb = CircuitBreaker("primary", failure_threshold=3, recovery_timeout=30.0, clock=clock)

    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    # 成功后清零计数，再失败两次不会触发熔断
    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED


def test_open_to_half_open_and_recover_on_success():
    clock = FakeClock()
    cb = CircuitBreaker(
        "primary",
        failure_threshold=2,
        recovery_timeout=10.0,
        half_open_max_calls=1,
        clock=clock,
    )

    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # 冷却期未过（9.9 秒）仍然拒绝
    clock.advance(9.9)
    assert cb.allow_request() is False

    # 冷却期满（10.0 秒）进入 HALF_OPEN，只放行 1 个探测请求
    clock.advance(0.1)
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # 超出 half_open_max_calls，拦住并发洪峰

    # 探测成功 → 恢复 CLOSED
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True


def test_half_open_failure_reopens_circuit():
    clock = FakeClock()
    cb = CircuitBreaker("primary", failure_threshold=2, recovery_timeout=10.0, clock=clock)

    cb.record_failure()
    cb.record_failure()
    clock.advance(10.0)
    assert cb.allow_request() is True  # 进入 HALF_OPEN

    # 半开探测失败 → 立刻重新进入 OPEN 并重新计时
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    clock.advance(9.0)
    assert cb.allow_request() is False
    clock.advance(1.0)
    assert cb.state == CircuitState.HALF_OPEN
