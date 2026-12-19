"""Helpers shared by the ASR backends.  Only numpy / soundfile: no torch."""
from __future__ import annotations

from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16000

WHISPER_SIZES = {
    "base", "tiny", "small", "medium",
    "large", "large-v1", "large-v2", "large-v3",
    "turbo", "large-v3-turbo",
}


def check_size(model_size: str) -> None:
    if model_size not in WHISPER_SIZES:
        raise ValueError(f"model_size must be one of {sorted(WHISPER_SIZES)}, got '{model_size}'")


def to_array(audio: str | BinaryIO) -> np.ndarray:
    """Decode a file path or WAV buffer to 16 kHz mono float32."""
    import soundfile as sf
    from ...native.audio import resample

    data, sr = sf.read(audio, dtype="float32", always_2d=True)
    return resample(data.mean(axis=1), sr, SAMPLE_RATE)


def is_sinhala(language: str | None) -> bool:
    return language in ("si", "Si")


def sinhala(audio: str | BinaryIO | np.ndarray) -> str:
    """Sinhala goes to a dedicated fine-tuned Whisper (needs the ``sinhala`` extra)."""
    from ...whisper_sinhala import whisper_sinhala

    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
    except ModuleNotFoundError as err:
        from ..._optional import missing_extra

        raise missing_extra(err, "Sinhala transcription (language='si')", "sinhala") from err

    if isinstance(audio, str):
        return whisper_sinhala(audio)
    arr = audio if isinstance(audio, np.ndarray) else to_array(audio)
    return whisper_sinhala({"array": arr, "sampling_rate": SAMPLE_RATE})
