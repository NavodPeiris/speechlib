"""AssemblyAI cloud backend."""
from __future__ import annotations

import os
import tempfile
from typing import BinaryIO

import assemblyai as aai

from ..base import BaseASR


class AssemblyAIASR(BaseASR):
    """
    AssemblyAI cloud transcription.

    Parameters
    ----------
    api_key : str
        AssemblyAI API key.
    speech_model : aai.SpeechModel
        Model variant to use (default ``aai.SpeechModel.nano``).
    """

    def __init__(self, api_key: str, speech_model=None):
        self.api_key = api_key
        self.speech_model = speech_model or aai.SpeechModel.nano

    def transcribe(self, audio: str | BinaryIO, language: str | None) -> str:
        aai.settings.api_key = self.api_key
        config_kwargs: dict = {"speech_model": self.speech_model}
        if language:
            config_kwargs["language_code"] = language
        else:
            config_kwargs["language_detection"] = True
        config = aai.TranscriptionConfig(**config_kwargs)
        if not isinstance(audio, str):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio.read())
                tmp_path = tmp.name
            try:
                transcript = aai.Transcriber(config=config).transcribe(tmp_path)
            finally:
                os.remove(tmp_path)
        else:
            transcript = aai.Transcriber(config=config).transcribe(audio)
        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"AssemblyAI error: {transcript.error}")
        return transcript.text
