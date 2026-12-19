"""
ASR backends, one module each, imported on first use so that only the chosen
backend's dependencies load (``FasterWhisperASR`` needs no torch).
"""
from ..._optional import import_backend

# name -> (module, extra that provides its dependencies; None = core install)
_BACKENDS = {
    "FasterWhisperASR": (".faster_whisper_asr", None),
    "WhisperASR": (".whisper_asr", "whisper"),
    "CustomWhisperASR": (".whisper_asr", "whisper"),
    "HuggingFaceASR": (".huggingface_asr", "huggingface"),
    "AssemblyAIASR": (".assemblyai_asr", "assemblyai"),
}


def __getattr__(name):
    if name in _BACKENDS:
        module, extra = _BACKENDS[name]
        value = getattr(import_backend(module, __name__, name, extra), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_BACKENDS)
