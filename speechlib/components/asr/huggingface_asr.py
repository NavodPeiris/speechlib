"""Hugging Face transformers backend (transformers + torch)."""
from __future__ import annotations

from typing import BinaryIO

import torch
from transformers import pipeline as hf_pipeline

from ..base import BaseASR
from ._common import SAMPLE_RATE, to_array

_model_cache: dict = {}


class HuggingFaceASR(BaseASR):
    """
    Any HuggingFace ``automatic-speech-recognition`` model.

    Parameters
    ----------
    model_id : str
        HuggingFace model identifier (e.g. ``"openai/whisper-small"``).
    **kwargs
        Extra keyword arguments forwarded to the pipeline ``generate_kwargs``.
    """

    def __init__(self, model_id: str, **kwargs):
        self.model_id = model_id
        self.kwargs = kwargs

    def _get_model(self):
        key = ("huggingface", self.model_id)
        if key not in _model_cache:
            if torch.cuda.is_available():
                device, dtype = 0, torch.float16
            else:
                device, dtype = "cpu", torch.float32
            _model_cache[key] = hf_pipeline(
                "automatic-speech-recognition",
                model=self.model_id,
                device=device,
                torch_dtype=dtype,
            )
        return _model_cache[key]

    def transcribe(self, audio: str | BinaryIO, language: str | None) -> str:
        if not isinstance(audio, str):
            audio = {"array": to_array(audio), "sampling_rate": SAMPLE_RATE}
        pipe = self._get_model()
        result = pipe(audio, generate_kwargs=self.kwargs) if self.kwargs else pipe(audio)
        return result["text"]
