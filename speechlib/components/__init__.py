from .._optional import import_backend
from .base import BaseDiarizer, BaseRecognizer, BaseASR

# Backends are imported on first use so that a torch-free install (e.g. the
# ONNX components in ``speechlib.native``) never imports torch / pyannote.
# name -> (module, extra that provides its dependencies; None = core install)
_LAZY = {
    "PyAnnoteDiarizer": (".diarizer", "pyannote"),
    "SpeechBrainRecognizer": (".recognizer", "speechbrain"),
    "WhisperASR": (".asr", None),
    "FasterWhisperASR": (".asr", None),
    "CustomWhisperASR": (".asr", None),
    "HuggingFaceASR": (".asr", None),
    "AssemblyAIASR": (".asr", None),
}


def __getattr__(name):
    if name in _LAZY:
        module, extra = _LAZY[name]
        value = getattr(import_backend(module, __name__, name, extra), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BaseDiarizer", "BaseRecognizer", "BaseASR", *_LAZY]
