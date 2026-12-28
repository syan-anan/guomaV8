"""CPU budgets and a request deadline shared with optional backends."""
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar

_deadline = ContextVar("inference_deadline", default=None)


class DependencyUnavailable(RuntimeError):
    pass


@contextmanager
def inference_deadline(deadline):
    token = _deadline.set(deadline)
    try:
        remaining_time()
        yield
    finally:
        _deadline.reset(token)


def remaining_time(limit=None):
    deadline = _deadline.get()
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError("推理超时")
    if remaining is None:
        return limit
    return remaining if limit is None else min(limit, remaining)


def configure_cpu():
    from config import CPU_THREADS
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(CPU_THREADS)
    import cv2
    cv2.setNumThreads(CPU_THREADS)
    import onnxruntime as ort
    original = getattr(ort, "_syandav8_inference_session", ort.InferenceSession)
    if not getattr(ort, "_syandav8_thread_limit_installed", False):
        class LimitedInferenceSession(original):
            def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
                options = sess_options or ort.SessionOptions()
                options.intra_op_num_threads = min(options.intra_op_num_threads or CPU_THREADS, CPU_THREADS)
                options.inter_op_num_threads = 1
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                super().__init__(path_or_bytes, options, *args, **kwargs)
        ort._syandav8_inference_session = original
        ort.InferenceSession = LimitedInferenceSession
        ort._syandav8_thread_limit_installed = True


def lower_process_priority():
    if os.name == "nt" and os.getenv("PROCESS_PRIORITY", "below_normal") == "below_normal":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    elif os.name == "posix" and os.getenv("PROCESS_NICE", "0") == "1":
        try:
            os.nice(5)
        except OSError:
            pass
