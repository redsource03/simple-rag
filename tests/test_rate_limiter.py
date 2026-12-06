"""Tests for simple_rag.llm.rate_limiter module.

Covers:
- A single unified semaphore shared by the sync and async call paths
- The configured limit means exactly one in-flight request across both paths
"""

import asyncio
import threading
from unittest.mock import patch

import pytest
from neo4j_graphrag.llm import OpenAILLM
from simple_rag.llm.rate_limiter import RateLimitedOllamaLLM

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_llm(max_concurrent: int = 1) -> RateLimitedOllamaLLM:
    """Create a RateLimitedOllamaLLM with the OpenAI SDK init stubbed out."""
    with patch("simple_rag.llm.rate_limiter.OpenAILLM.__init__", return_value=None):
        llm = RateLimitedOllamaLLM(model_name="test-model", max_concurrent=max_concurrent)
    return llm


# ---------------------------------------------------------------------------
# Unified semaphore
# ---------------------------------------------------------------------------


class TestUnifiedSemaphore:
    def test_single_sem_attribute(self) -> None:
        """The limiter exposes exactly one semaphore (no separate sync/async)."""
        llm = _make_llm(max_concurrent=2)
        assert isinstance(llm._sem, threading.Semaphore)
        assert not hasattr(llm, "_sync_sem")
        assert not hasattr(llm, "_async_sem")

    def test_max_concurrent_is_stored(self) -> None:
        llm = _make_llm(max_concurrent=5)
        assert llm._max_concurrent == 5


# ---------------------------------------------------------------------------
# Async limiting
# ---------------------------------------------------------------------------


class TestAsyncLimiting:
    @pytest.mark.asyncio
    async def test_async_calls_are_serialized(self) -> None:
        """With limit 1, concurrent ainvoke calls never overlap."""
        llm = _make_llm(max_concurrent=1)

        in_flight = 0
        max_in_flight = 0
        lock = asyncio.Lock()

        async def fake_ainvoke(self: object, *args: object, **kwargs: object) -> str:
            nonlocal in_flight, max_in_flight
            async with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.01)
            async with lock:
                in_flight -= 1
            return "response"

        with patch.object(OpenAILLM, "ainvoke", new=fake_ainvoke):
            await asyncio.gather(*(llm.ainvoke() for _ in range(5)))

        assert max_in_flight == 1

    @pytest.mark.asyncio
    async def test_async_limit_allows_configured_concurrency(self) -> None:
        """With limit 3, up to 3 async calls may overlap."""
        llm = _make_llm(max_concurrent=3)

        in_flight = 0
        max_in_flight = 0
        lock = asyncio.Lock()

        async def fake_ainvoke(self: object, *args: object, **kwargs: object) -> str:
            nonlocal in_flight, max_in_flight
            async with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.01)
            async with lock:
                in_flight -= 1
            return "response"

        with patch.object(OpenAILLM, "ainvoke", new=fake_ainvoke):
            await asyncio.gather(*(llm.ainvoke() for _ in range(6)))

        assert max_in_flight == 3

    @pytest.mark.asyncio
    async def test_async_semaphore_released_on_error(self) -> None:
        """The semaphore is released even when the async call raises."""
        llm = _make_llm(max_concurrent=1)

        async def fake_ainvoke(self: object, *args: object, **kwargs: object) -> str:
            raise RuntimeError("boom")

        with patch.object(OpenAILLM, "ainvoke", new=fake_ainvoke):
            with pytest.raises(RuntimeError):
                await llm.ainvoke()

        # The semaphore must be free again: a subsequent call can acquire it.
        acquired = await asyncio.to_thread(llm._sem.acquire, True, 0.1)
        assert acquired


# ---------------------------------------------------------------------------
# Sync limiting
# ---------------------------------------------------------------------------


class TestSyncLimiting:
    def test_sync_calls_are_serialized(self) -> None:
        """With limit 1, concurrent sync invoke calls never overlap."""
        llm = _make_llm(max_concurrent=1)

        in_flight = 0
        max_in_flight = 0
        lock = threading.Lock()

        def fake_invoke(self: object, *args: object, **kwargs: object) -> str:
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            threading.Event().wait(0.01)
            with lock:
                in_flight -= 1
            return "response"

        with patch.object(OpenAILLM, "invoke", new=fake_invoke):
            threads = [threading.Thread(target=llm.invoke) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert max_in_flight == 1


# ---------------------------------------------------------------------------
# Cross-path limiting
# ---------------------------------------------------------------------------


class TestCrossPathLimiting:
    @pytest.mark.asyncio
    async def test_sync_and_async_share_one_limit(self) -> None:
        """A sync caller holding the limit blocks an async caller (and vice versa).

        With limit 1, the async ainvoke must wait for the sync invoke to finish —
        separate sync/async semaphores would allow them to overlap. The sync
        invoke's completion is the signal: the async call cannot have acquired
        the limit before the sync one finished.
        """
        llm = _make_llm(max_concurrent=1)

        sync_started = threading.Event()
        sync_release = threading.Event()
        order: list[str] = []

        def fake_invoke(self: object, *args: object, **kwargs: object) -> str:
            sync_started.set()
            sync_release.wait(timeout=2.0)
            order.append("sync-done")
            return "response"

        async def fake_ainvoke(self: object, *args: object, **kwargs: object) -> str:
            order.append("async-done")
            return "response"

        with patch.object(OpenAILLM, "invoke", new=fake_invoke):
            with patch.object(OpenAILLM, "ainvoke", new=fake_ainvoke):
                sync_thread = threading.Thread(target=llm.invoke)
                sync_thread.start()
                sync_started.wait(timeout=2.0)

                # The async call must block until the sync call releases the limit.
                async_call = asyncio.create_task(llm.ainvoke())
                await asyncio.sleep(0.05)
                assert not async_call.done()  # still waiting for the semaphore

                sync_release.set()
                await asyncio.wait_for(async_call, timeout=2.0)
                sync_thread.join(timeout=2.0)

        # The async call completed only after the sync call released the limit.
        assert order == ["sync-done", "async-done"]
