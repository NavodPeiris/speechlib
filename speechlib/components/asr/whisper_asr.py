"""OpenAI Whisper backends (openai-whisper + torch)."""
from __future__ import annotations

import os
from typing import BinaryIO

import torch
import whisper

from ..base import BaseASR
from ._common import check_size, is_sinhala, sinhala, to_array

_model_cache: dict = {}


class WhisperASR(BaseASR):
    """
    OpenAI Whisper backend.

    Parameters
    ----------
    model_size : str
        One of: tiny, base, small, medium, large, large-v1, large-v2,
        large-v3, turbo, large-v3-turbo.
    **kwargs
        Any keyword argument accepted by ``whisper.Whisper.transcribe``
        (e.g. ``beam_size``, ``temperature``, ``patience``,
        ``condition_on_previous_text``).
    """

    def __init__(self, model_size: str = "tiny", **kwargs):
        check_size(model_size)
        self.model_size = model_size
        self.kwargs = kwargs

    def _get_model(self):
        key = ("whisper", self.model_size)
        if key not in _model_cache:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model_cache[key] = whisper.load_model(self.model_size, device=device)
        return _model_cache[key]

    def transcribe(self, audio: str | BinaryIO, language: str | None) -> str:
        if is_sinhala(language):
            return sinhala(audio)
        if not isinstance(audio, str):
            audio = to_array(audio)
        model = self._get_model()
        fp16 = torch.cuda.is_available()
        result = model.transcribe(audio, language=language, fp16=fp16, **self.kwargs)
        return result["text"]


class CustomWhisperASR(BaseASR):
    """
    Local fine-tuned Whisper checkpoint loaded from disk.

    Parameters
    ----------
    model_path : str
        Absolute path to the ``.pt`` model checkpoint file.
    **kwargs
        Any keyword argument accepted by ``whisper.Whisper.transcribe``.
    """

    def __init__(self, model_path: str, **kwargs):
        self.model_path = model_path
        self.kwargs = kwargs

    def _get_model(self):
        key = ("custom", self.model_path)
        if key not in _model_cache:
            model_folder = os.path.dirname(self.model_path) + "/"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model_cache[key] = whisper.load_model(
                self.model_path, download_root=model_folder, device=device
            )
        return _model_cache[key]

    def transcribe(self, audio: str | BinaryIO, language: str | None) -> str:
        if not isinstance(audio, str):
            audio = to_array(audio)
        model = self._get_model()
        fp16 = torch.cuda.is_available()
        result = model.transcribe(audio, language=language, fp16=fp16, **self.kwargs)
        return result["text"]
