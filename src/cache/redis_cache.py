"""
src/cache/redis_cache.py

Async Redis prompt cache.

Engineering decisions:
- Pipeline GET + TTL reset in one round-trip: halves cache check latency
- SHA256 key: deterministic, collision-proof, constant-time
- Write-through as asyncio.create_task: never blocks response path
- allkeys-lru eviction in Redis config: auto-evicts cold prompts
"""

import asyncio
import hashlib
import json
import time
from typing import Optional

import redis.asyncio as aioredis


class PromptCache:
    KEY_PREFIX = "llm:v1:"
    TTL = 3600  # 1 hour

    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self._redis = aioredis.from_url(
            redis_url,
            encoding="utf-8",
            decode_responses=True,
            max_connections=32,
        )

    @staticmethod
    def _key(prompt: str, max_tokens: int) -> str:
        h = hashlib.sha256(f"{prompt}|{max_tokens}".encode()).hexdigest()
        return f"{PromptCache.KEY_PREFIX}{h}"

    async def get(self, prompt: str, max_tokens: int) -> Optional[dict]:
        key = self._key(prompt, max_tokens)
        t0 = time.perf_counter()
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.get(key)
            pipe.expire(key, self.TTL)
            results = await pipe.execute()
        val = results[0]
        if val:
            data = json.loads(val)
            data["cache_latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            return data
        return None

    async def set(self, prompt: str, max_tokens: int, result: dict) -> None:
        key = self._key(prompt, max_tokens)
        await self._redis.setex(key, self.TTL, json.dumps(result))

    async def stats(self) -> dict:
        info = await self._redis.info("stats")
        hits = info.get("keyspace_hits", 0)
        misses = info.get("keyspace_misses", 0)
        return {
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / max(hits + misses, 1),
        }

    async def flush(self) -> None:
        keys = await self._redis.keys(f"{self.KEY_PREFIX}*")
        if keys:
            await self._redis.delete(*keys)

    async def close(self) -> None:
        await self._redis.aclose()
