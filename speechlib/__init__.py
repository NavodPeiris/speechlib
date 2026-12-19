from importlib import import_module

from .pipeline import Pipeline
from .components import BaseDiarizer, BaseRecognizer, BaseASR

_LAZY = {
    "PyAnnoteDiarizer",
    "SpeechBrainRecognizer",
    "WhisperASR",
    "FasterWhisperASR",
    "CustomWhisperASR",
    "HuggingFaceASR",
    "AssemblyAIASR",
}


def __getattr__(name):
    if name in _LAZY:
        value = getattr(import_module(".components", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Pipeline",
    "BaseDiarizer",
    "BaseRecognizer",
    "BaseASR",
    *sorted(_LAZY),
]
