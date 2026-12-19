"""Model download and ONNX Runtime session helpers for the native backend."""
from __future__ import annotations

import os
from typing import Sequence

_dlls_loaded = False


def _ort():
    try:
        import onnxruntime
    except ModuleNotFoundError as err:
        from .._optional import missing_extra

        raise missing_extra(err, "The native backend", "native") from err
    return onnxruntime


def fetch(repo_id: str, filenames: Sequence[str], revision: str | None = None) -> list[str]:
    """Download ``filenames`` from a Hugging Face repo (cached) and return local paths."""
    from huggingface_hub import hf_hub_download

    return [hf_hub_download(repo_id, f, revision=revision) for f in filenames]


def _load_cuda_dlls() -> None:
    """Make CUDA / cuDNN from the ``nvidia-*`` pip packages visible to onnxruntime-gpu."""
    global _dlls_loaded
    if _dlls_loaded:
        return
    ort = _ort()

    if hasattr(ort, "preload_dlls"):  # onnxruntime-gpu >= 1.21
        try:
            ort.preload_dlls()
        except Exception:
            pass  # fall back to CUDA libraries on the system path
    _dlls_loaded = True


_SHADOW_WARNING = (
    "onnxruntime-gpu is installed but the CPU-only 'onnxruntime' package is shadowing it "
    "(faster-whisper depends on it), so the GPU will not be used. Fix with:\n"
    "    pip uninstall -y onnxruntime onnxruntime-gpu\n"
    '    pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"'
)
_warned = False


def _check_shadowed_gpu_build(available: list[str]) -> None:
    global _warned
    if _warned or "CUDAExecutionProvider" in available:
        return
    from importlib import metadata

    try:
        metadata.version("onnxruntime-gpu")
        metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        return
    import warnings

    warnings.warn(_SHADOW_WARNING, RuntimeWarning, stacklevel=3)
    _warned = True


def default_providers() -> list[str]:
    """CUDA when onnxruntime-gpu is installed and a GPU is usable, else CPU."""
    ort = _ort()

    available = ort.get_available_providers()
    _check_shadowed_gpu_build(available)
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available] or available


def uses_cuda(session) -> bool:
    return "CUDAExecutionProvider" in session.get_providers()


def create_session(model_path: str, providers: Sequence[str] | None = None, threads: int | None = None):
    ort = _ort()

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    providers = list(providers or default_providers())
    if "CUDAExecutionProvider" in providers:
        _load_cuda_dlls()
        # Input lengths change every chunk: exhaustive cuDNN search would rerun per shape.
        providers = [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}) if p == "CUDAExecutionProvider" else p
            for p in providers
        ]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # errors only (CUDA memcpy-node notices are expected)
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)
