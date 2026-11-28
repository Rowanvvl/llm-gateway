"""Locust 交互式压测脚本（M7）。

使用方式：
1. 启动网关：uv run python -m llm_gateway
2. 安装并运行 Locust：
   uvx --from locust locust -f benchmarks/locustfile.py --host http://127.0.0.1:8000
3. 浏览器打开 http://127.0.0.1:8089 设置并发用户数开始压测。
"""

import os
import random

from locust import HttpUser, between, task

API_KEY = os.getenv("LOCUST_API_KEY", "sk-gw-dev-admin")
MODEL = os.getenv("LOCUST_MODEL", "auto")

HOT_PROMPTS = [
    "什么是熔断器？",
    "解释一下令牌桶限流算法",
    "LLM 网关有什么作用？",
    "你好",
]


class GatewayUser(HttpUser):
    wait_time = between(0.1, 0.5)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {API_KEY}"}

    @task(6)
    def hot_query(self) -> None:
        """高频热点问题（用于验证缓存命中率与降本效果）。"""
        self.client.post(
            "/v1/chat/completions",
            headers=self._headers(),
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": random.choice(HOT_PROMPTS)}],
            },
            name="/v1/chat/completions [hot]",
        )

    @task(4)
    def unique_query(self) -> None:
        """长尾唯一问题（用于验证缓存未命中时的路由与转发吞吐）。"""
        rid = random.randint(1, 10_000_000)
        self.client.post(
            "/v1/chat/completions",
            headers=self._headers(),
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": f"请分析编号 {rid} 的分布式系统架构"}],
            },
            name="/v1/chat/completions [unique]",
        )
