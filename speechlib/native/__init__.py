"""
Native backend: torch-free diarization and speaker recognition on ONNX Runtime.

Requires only ``numpy``, ``onnxruntime``, ``soundfile`` and ``huggingface_hub``
(for the one-time model download)::

    pip install speechlib[native]

The components implement the regular ``BaseDiarizer`` / ``BaseRecognizer``
interfaces, so they drop straight into ``speechlib.Pipeline``.
"""
from .audio import load_audio, resample
from .diarizer import NemotronDiarizer, StreamingSession
from .recognizer import EcapaRecognizer

__all__ = ["NemotronDiarizer", "StreamingSession", "EcapaRecognizer", "load_audio", "resample"]
