"""Bound both running work and queued work, including after client timeouts."""
import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor

from solver.runtime import inference_deadline


class InferenceBusy(Exception):
    pass


class InferencePool:
    def __init__(self, workers, queue_limit, name="solver"):
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
        self._slots = threading.BoundedSemaphore(workers + queue_limit)
        self._lock = threading.Lock()
        self._pending = 0
        self.workers = workers
        self.capacity = workers + queue_limit

    async def run(self, fn, *args, deadline=None, **kwargs):
        import time
        if deadline is not None and deadline <= time.monotonic():
            raise TimeoutError("推理超时")
        if not self._slots.acquire(blocking=False):
            raise InferenceBusy("推理队列已满，请稍后重试")
        with self._lock:
            self._pending += 1

        def invoke():
            with inference_deadline(deadline):
                return fn(*args, **kwargs)

        def finished(future):
            with self._lock:
                self._pending -= 1
            self._slots.release()

        try:
            context = contextvars.copy_context()
            future = self._executor.submit(context.run, invoke)
        except BaseException:
            finished(None)
            raise
        future.add_done_callback(finished)
        waiting = asyncio.wrap_future(future)
        waiting.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        timeout = None if deadline is None else max(0, deadline - time.monotonic())
        try:
            return await asyncio.wait_for(asyncio.shield(waiting), timeout)
        except (TimeoutError, asyncio.CancelledError):
            # Only queued work can be cancelled; running work retains its slot.
            future.cancel()
            raise

    def snapshot(self):
        with self._lock:
            return {"pending": self._pending, "capacity": self.capacity, "workers": self.workers}

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
