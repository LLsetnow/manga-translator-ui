"""Shared re-entrant lock for local GPU/CUDA/ONNX model inference.

ConcurrentPipeline can run multiple Detection/OCR and Inpaint worker threads in
parallel (`max_workers > 1`). Sharing a single CUDA device and stateful PyTorch
/ ONNX Runtime model instances concurrently across threads on Windows WDDM can
trigger native access violations (`0xC0000005` in `nvcuda64.dll`). Serializing
local GPU inference keeps single-GPU utilization high while allowing network I/O
stages (LLM translation, HTTP streaming) and CPU/disk work to run in parallel.
"""

from contextlib import contextmanager
import threading

_GPU_INFERENCE_LOCK = threading.RLock()


def get_gpu_inference_lock() -> threading.RLock:
    return _GPU_INFERENCE_LOCK


@contextmanager
def gpu_inference_guard():
    with _GPU_INFERENCE_LOCK:
        yield
