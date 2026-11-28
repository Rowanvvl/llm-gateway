"""智能路由器（Smart Router）：按请求复杂度动态选择便宜模型或旗舰模型（M5）。

工作方式：
1. 客户端传入 model="auto"（可配置别名）时触发智能路由；指定具体模型时保持原样不干预；
2. ComplexityScorer 对请求做多维度打分（0.0 ~ 1.0）：
   - 输入长度 & 多轮对话深度
   - 代码块 / 报错堆栈 / 系统架构 / 数学证明 / 深度分析等复杂度特征
   - 是否包含 tools（Agent 工具调用）或结构化输出约束
   - 较大的 max_tokens 输出预算
3. 按阈值映射到 simple / medium / complex 三个档位，再转换成对应的具体模型（或 M2 逻辑模型别名），
   天然兼容 M2 的重试/Fallback/熔断以及 M4 的按模型分桶缓存。
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RouteTier(StrEnum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


@dataclass(frozen=True)
class ComplexityAssessment:
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RouteDecision:
    tier: RouteTier
    selected_model: str
    score: float
    reasons: tuple[str, ...]


class ComplexityScorer(ABC):
    """请求复杂度评分接口（默认用零延迟启发式评分，也可替换为本地分类小模型）。"""

    @abstractmethod
    def score(self, payload: dict[str, Any]) -> ComplexityAssessment:
        """返回 [0.0, 1.0] 的复杂度分值与可解释原因标签。"""


_CODE_PATTERNS = re.compile(
    r"(```|traceback|exception|def\s+\w+|class\s+\w+|select\s+.+\s+from\s+|"
    r"架构设计|性能优化|重构|并发|死锁|源码分析|时间复杂度|算法设计|debug|refactor)",
    re.IGNORECASE,
)

_REASONING_PATTERNS = re.compile(
    r"(证明|推导|微积分|线性代数|概率论|博弈论|深度分析|全面对比|详细拆解|"
    r"step by step|prove|derive|mathematical|trade-?off|system design)",
    re.IGNORECASE,
)


class HeuristicComplexityScorer(ComplexityScorer):
    """零延迟、完全可解释的多维度启发式复杂度评分器。"""

    def score(self, payload: dict[str, Any]) -> ComplexityAssessment:
        messages = payload.get("messages") or []
        score = 0.0
        reasons: list[str] = []

        # 1. 提取文本并统计长度与对话轮次
        texts: list[str] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                # 多模态输入（图片/音频等）本身复杂度较高
                score += 0.35
                reasons.append("multimodal")
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        texts.append(part["text"])

        full_text = "\n".join(texts)
        char_len = len(full_text)
        turn_count = len(messages)

        if char_len >= 1500:
            score += 0.45
            reasons.append("very_long_prompt")
        elif char_len >= 400:
            score += 0.25
            reasons.append("long_prompt")
        elif char_len >= 120:
            score += 0.12
            reasons.append("medium_prompt")

        if turn_count >= 6:
            score += 0.20
            reasons.append("deep_multi_turn")
        elif turn_count >= 3:
            score += 0.10
            reasons.append("multi_turn")

        # 2. 代码、系统工程与推理关键词检测
        if _CODE_PATTERNS.search(full_text):
            score += 0.35
            reasons.append("code_or_engineering")

        if _REASONING_PATTERNS.search(full_text):
            score += 0.35
            reasons.append("deep_reasoning")

        # 3. 工具调用（Agent）与严格结构化输出约束
        if payload.get("tools") or payload.get("tool_choice"):
            score += 0.40
            reasons.append("tool_calling")

        if payload.get("response_format"):
            score += 0.15
            reasons.append("structured_output")

        # 4. 大输出预算通常意味着长文或大段代码生成
        max_tokens = payload.get("max_tokens")
        if isinstance(max_tokens, int) and max_tokens >= 2048:
            score += 0.15
            reasons.append("large_output_budget")

        final_score = round(min(1.0, score), 4)
        return ComplexityAssessment(
            score=final_score,
            reasons=tuple(reasons) or ("short_simple_query",),
        )


class SmartRouter:
    """将逻辑别名（默认 'auto'）按复杂度分流到不同档位的模型，并统计分流比例。"""

    def __init__(
        self,
        *,
        alias: str = "auto",
        tier_models: dict[RouteTier, str],
        simple_threshold: float = 0.35,
        complex_threshold: float = 0.65,
        scorer: ComplexityScorer | None = None,
    ) -> None:
        self.alias = alias
        self._tier_models = tier_models
        self._simple_threshold = simple_threshold
        self._complex_threshold = complex_threshold
        self._scorer = scorer or HeuristicComplexityScorer()
        self._counts: dict[RouteTier, int] = {
            RouteTier.SIMPLE: 0,
            RouteTier.MEDIUM: 0,
            RouteTier.COMPLEX: 0,
        }

    def should_route(self, requested_model: str) -> bool:
        return requested_model == self.alias

    def route(
        self,
        payload: dict[str, Any],
        *,
        override_tier: str | None = None,
    ) -> RouteDecision:
        """根据复杂度评分（或显式请求头覆盖）决定本次请求的目标档位与模型。"""
        if override_tier and override_tier.lower() in {t.value for t in RouteTier}:
            tier = RouteTier(override_tier.lower())
            decision = RouteDecision(
                tier=tier,
                selected_model=self._tier_models[tier],
                score=1.0
                if tier == RouteTier.COMPLEX
                else (0.5 if tier == RouteTier.MEDIUM else 0.0),
                reasons=("header_override",),
            )
            self._counts[tier] += 1
            return decision

        assessment = self._scorer.score(payload)
        if assessment.score < self._simple_threshold:
            tier = RouteTier.SIMPLE
        elif assessment.score < self._complex_threshold:
            tier = RouteTier.MEDIUM
        else:
            tier = RouteTier.COMPLEX

        self._counts[tier] += 1
        return RouteDecision(
            tier=tier,
            selected_model=self._tier_models[tier],
            score=assessment.score,
            reasons=assessment.reasons,
        )

    def update_config(
        self,
        *,
        tier_models: dict[RouteTier, str] | None = None,
        simple_threshold: float | None = None,
        complex_threshold: float | None = None,
    ) -> None:
        """热更新智能路由的档位模型映射与阈值。"""
        if tier_models is not None:
            self._tier_models.update(tier_models)
        if simple_threshold is not None:
            self._simple_threshold = simple_threshold
        if complex_threshold is not None:
            self._complex_threshold = complex_threshold

    def stats(self) -> dict[str, Any]:
        """导出各档位分流统计与便宜模型占比，用于 /health/routing 观测。"""
        total = sum(self._counts.values())
        ratios = {
            tier.value: round(count / total, 4) if total > 0 else 0.0
            for tier, count in self._counts.items()
        }
        return {
            "alias": self.alias,
            "tier_models": {t.value: m for t, m in self._tier_models.items()},
            "total_routed": total,
            "counts": {t.value: c for t, c in self._counts.items()},
            "ratios": ratios,
        }


def route_headers(decision: RouteDecision | None) -> dict[str, str]:
    """生成智能路由观测响应头。"""
    if decision is None:
        return {}
    return {
        "X-Gateway-Route-Tier": decision.tier.value,
        "X-Gateway-Route-Score": f"{decision.score:.2f}",
        "X-Gateway-Route-Reason": ",".join(decision.reasons),
    }
