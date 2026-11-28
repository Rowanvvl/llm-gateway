"""两级响应缓存：L1 精确缓存（Exact）+ L2 语义缓存（Semantic）（M4）。

架构设计：
1. L1 精确缓存：对 (model, messages, 关键采样参数) 做规范化 SHA-256 哈希，O(1) 命中，
   零向量计算开销；底层用 OrderedDict 实现 LRU 淘汰 + TTL 过期。
2. L2 语义缓存：L1 未命中时，把对话文本编码为单位向量，在同 model 桶内计算余弦相似度；
   若最高相似度 >= similarity_threshold 则复用历史回答。
3. 可插拔 Embedder：
   - OpenAICompatibleEmbedder：调用上游 /v1/embeddings（如硅基流动 BAAI/bge-m3）；
   - HashNGramEmbedder：零依赖轻量本地向量化器（字符 2/3-gram 特征哈希），适合本地开发与单测。
"""

import hashlib
import json
import logging
import math
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("llm_gateway.cache")


class Embedder(ABC):
    """文本向量化接口（返回 L2 归一化后的单位向量，点积即余弦相似度）。"""

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """将文本编码为单位向量。"""

    async def aclose(self) -> None:
        return None


class HashNGramEmbedder(Embedder):
    """零依赖轻量本地向量化器：基于字符 2-gram / 3-gram 的特征哈希（Feature Hashing）。

    优点：无需下载大模型权重、毫秒级计算、确定性输出；
    生产环境可无缝替换为 OpenAICompatibleEmbedder（如 BAAI/bge-m3）。
    """

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    async def embed(self, text: str) -> list[float]:
        cleaned = " ".join(text.lower().split())
        vec = [0.0] * self._dim
        if not cleaned:
            return vec

        padded = f" {cleaned} "
        for n in (2, 3):
            for i in range(max(0, len(padded) - n + 1)):
                gram = padded[i : i + n]
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
                idx = int.from_bytes(digest, "little") % self._dim
                vec[idx] += 1.0
        return _l2_normalize(vec)


class OpenAICompatibleEmbedder(Embedder):
    """调用上游 OpenAI 兼容 /v1/embeddings 接口（如硅基流动 BAAI/bge-m3）。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.post(
            "embeddings",
            json={"model": self._model, "input": text},
        )
        resp.raise_for_status()
        data = resp.json()
        raw_vec = data["data"][0]["embedding"]
        return _l2_normalize([float(x) for x in raw_vec])

    async def aclose(self) -> None:
        await self._client.aclose()


@dataclass
class _CacheEntry:
    exact_key: str
    model: str
    response: dict[str, Any]
    vector: list[float] | None
    expires_at: float
    total_tokens: int


@dataclass(frozen=True)
class CacheLookupResult:
    hit: bool
    status: str  # "HIT-EXACT" | "HIT-SEMANTIC" | "MISS" | "BYPASS"
    response: dict[str, Any] | None = None
    similarity: float | None = None


class ResponseCache:
    """支持 TTL、LRU 淘汰与按模型分桶隔离的两级缓存。"""

    def __init__(
        self,
        *,
        enabled: bool = False,
        semantic_enabled: bool = True,
        similarity_threshold: float = 0.90,
        ttl_seconds: float = 3600.0,
        max_entries: int = 1000,
        max_temperature: float = 0.7,
        embedder: Embedder | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled = enabled
        self.semantic_enabled = semantic_enabled
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_temperature = max_temperature
        self._embedder = embedder or HashNGramEmbedder()
        self._clock = clock

        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._bypasses = 0
        self._saved_tokens = 0

    def should_bypass(self, payload: dict[str, Any], *, bypass_header: bool = False) -> bool:
        """判断本次请求是否应该绕过缓存。"""
        if not self.enabled or bypass_header:
            return True
        temp = payload.get("temperature")
        if isinstance(temp, (int, float)) and temp > self.max_temperature:
            return True
        # 带工具调用的 Agent 请求通常依赖实时外部状态，默认绕过缓存
        return bool(payload.get("tools") or payload.get("tool_choice"))

    async def lookup(
        self,
        payload: dict[str, Any],
        *,
        bypass_header: bool = False,
    ) -> CacheLookupResult:
        if not self.enabled:
            return CacheLookupResult(hit=False, status="DISABLED")

        if self.should_bypass(payload, bypass_header=bypass_header):
            self._bypasses += 1
            return CacheLookupResult(hit=False, status="BYPASS")

        now = self._clock()
        self._evict_expired(now)

        # 1. L1 精确缓存查找
        exact_key = _build_exact_key(payload)
        entry = self._entries.get(exact_key)
        if entry is not None:
            self._entries.move_to_end(exact_key)
            self._exact_hits += 1
            self._saved_tokens += entry.total_tokens
            return CacheLookupResult(
                hit=True,
                status="HIT-EXACT",
                response=entry.response,
                similarity=1.0,
            )

        # 2. L2 语义缓存查找（按 model 隔离，避免不同模型串答案）
        if self.semantic_enabled:
            query_text = _extract_semantic_text(payload)
            if query_text:
                query_vec = await self._safe_embed(query_text)
                if query_vec is not None:
                    best_entry, best_score = self._find_best_semantic(
                        str(payload["model"]), query_vec
                    )
                    if best_entry is not None and best_score >= self.similarity_threshold:
                        self._entries.move_to_end(best_entry.exact_key)
                        self._semantic_hits += 1
                        self._saved_tokens += best_entry.total_tokens
                        return CacheLookupResult(
                            hit=True,
                            status="HIT-SEMANTIC",
                            response=best_entry.response,
                            similarity=round(best_score, 4),
                        )

        self._misses += 1
        return CacheLookupResult(hit=False, status="MISS")

    async def store(
        self,
        payload: dict[str, Any],
        response: dict[str, Any],
        *,
        bypass_header: bool = False,
    ) -> None:
        if self.should_bypass(payload, bypass_header=bypass_header):
            return

        now = self._clock()
        self._evict_expired(now)

        exact_key = _build_exact_key(payload)
        vector: list[float] | None = None
        if self.semantic_enabled:
            text = _extract_semantic_text(payload)
            if text:
                vector = await self._safe_embed(text)

        total_tokens = _extract_total_tokens(response)
        self._entries[exact_key] = _CacheEntry(
            exact_key=exact_key,
            model=str(payload["model"]),
            response=response,
            vector=vector,
            expires_at=now + self.ttl_seconds,
            total_tokens=total_tokens,
        )
        self._entries.move_to_end(exact_key)

        # LRU 淘汰：超出容量上限时移除最久未访问的条目
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        """导出缓存命中率与节省 Token 统计，用于 /health/cache 观测。"""
        self._evict_expired(self._clock())
        total_lookups = self._exact_hits + self._semantic_hits + self._misses
        total_hits = self._exact_hits + self._semantic_hits
        hit_rate = round(total_hits / total_lookups, 4) if total_lookups > 0 else 0.0
        return {
            "enabled": self.enabled,
            "semantic_enabled": self.semantic_enabled,
            "similarity_threshold": self.similarity_threshold,
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "exact_hits": self._exact_hits,
            "semantic_hits": self._semantic_hits,
            "misses": self._misses,
            "bypasses": self._bypasses,
            "hit_rate": hit_rate,
            "saved_tokens": self._saved_tokens,
        }

    def clear(self) -> int:
        """清空所有缓存条目，返回清除的条目数。"""
        count = len(self._entries)
        self._entries.clear()
        return count

    async def aclose(self) -> None:
        await self._embedder.aclose()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if v.expires_at <= now]
        for key in expired:
            self._entries.pop(key, None)

    def _find_best_semantic(
        self, model: str, query_vec: list[float]
    ) -> tuple[_CacheEntry | None, float]:
        best_entry: _CacheEntry | None = None
        best_score = -1.0
        for entry in self._entries.values():
            if entry.model != model or entry.vector is None:
                continue
            score = _dot(query_vec, entry.vector)
            if score > best_score:
                best_score = score
                best_entry = entry
        return best_entry, best_score

    async def _safe_embed(self, text: str) -> list[float] | None:
        try:
            return await self._embedder.embed(text)
        except Exception as exc:
            logger.warning("语义缓存向量化失败，已自动降级跳过 L2：%r", exc)
            return None


def _build_exact_key(payload: dict[str, Any]) -> str:
    """把影响模型输出的字段规范化后取 SHA-256（忽略 stream / stream_options 等传输参数）。"""
    canonical = {
        "model": payload.get("model"),
        "messages": payload.get("messages"),
        "temperature": payload.get("temperature"),
        "top_p": payload.get("top_p"),
        "max_tokens": payload.get("max_tokens"),
        "response_format": payload.get("response_format"),
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_semantic_text(payload: dict[str, Any]) -> str:
    """将对话 messages 拼接成规范文本用于语义检索。"""
    parts: list[str] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(f"{role}:{content.strip()}")
    return "\n".join(parts)


def _extract_total_tokens(response: dict[str, Any]) -> int:
    usage = response.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int):
        return max(0, usage["total_tokens"])
    return 0


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    return [x / norm for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))
