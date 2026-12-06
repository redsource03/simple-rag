"""Rate-limited Ollama LLM wrapper.

Provides ``RateLimitedOllamaLLM``, a subclass of ``neo4j_graphrag.llm.OpenAILLM``
that caps concurrent requests to prevent Ollama rate-limit errors.

The cap is enforced with a single ``threading.Semaphore`` shared by both call
paths: the sync ``invoke`` path acquires it directly, and the async ``ainvoke``
path acquires it via ``asyncio.to_thread``. This guarantees that a configured
limit (e.g. ``OLLAMA_MAX_CONCURRENCY=1``) means exactly one in-flight request
across sync *and* async callers — separate sync/async semaphores would allow
double the configured concurrency.
"""

import asyncio
import threading
from typing import Any, Optional

from neo4j_graphrag.llm import OpenAILLM


class RateLimitedOllamaLLM(OpenAILLM):
    """OllamaLLM subclass that caps concurrent sync and async requests."""

    def __init__(
        self,
        model_name: str,
        max_concurrent: int = 1,
        model_params: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            model_params=model_params,
            **kwargs,
        )
        self._max_concurrent = max_concurrent
        self._sem = threading.Semaphore(max_concurrent)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        """Sync invoke with semaphore-based concurrency limiting."""
        with self._sem:
            return super().invoke(*args, **kwargs)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        """Async invoke with semaphore-based concurrency limiting.

        The semaphore is acquired on a worker thread (``asyncio.to_thread``).
        This does not deadlock: the async work itself runs on the event loop
        while the acquiring thread blocks, so the limiter only waits for the
        in-flight call to finish — it never waits for the event loop.
        """
        await asyncio.to_thread(self._sem.acquire)
        try:
            return await super().ainvoke(*args, **kwargs)
        finally:
            self._sem.release()
