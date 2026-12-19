"""faster-whisper backend (CTranslate2): no torch needed."""
from __future__ import annotations

import inspect
import os
from typing import BinaryIO

import ctranslate2
import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel

from ..base import BaseASR
from ._common import SAMPLE_RATE, check_size, is_sinhala, sinhala, to_array

_model_cache: dict = {}


class FasterWhisperASR(BaseASR):
    """
    faster-whisper backend — lower memory, faster inference than OpenAI Whisper.

    Parameters
    ----------
    model_size : str
        One of: tiny, base, small, medium, large, large-v1, large-v2,
        large-v3, turbo, large-v3-turbo.
    quantization : bool
        Use int8 quantization for reduced memory and faster CPU/GPU inference.
    num_workers : int | None
        Model replicas that transcribe concurrently when the pipeline calls
        ``transcribe`` from several threads (CTranslate2 serialises calls
        with a single worker).  ``None`` → 1 on GPU, up to 4 on CPU.  Each
        worker costs extra memory.
    cpu_threads : int | None
        Threads per worker on CPU.  ``None`` → cores split evenly across workers.
    batch_size : int | None
        Segments per batched forward pass when the pipeline transcribes many
        segments at once (``transcribe_batch``).  ``None`` → 16 on GPU
        (several times faster than one call per segment) and disabled on
        CPU (parallel workers are faster there); ``0`` disables batching.
    **kwargs
        Any keyword argument accepted by ``WhisperModel.transcribe``
        (e.g. ``beam_size``, ``temperature``, ``patience``,
        ``condition_on_previous_text``).  ``beam_size`` defaults to 5.
    """

    def __init__(
        self,
        model_size: str = "tiny",
        quantization: bool = False,
        num_workers: int | None = None,
        cpu_threads: int | None = None,
        batch_size: int | None = None,
        **kwargs,
    ):
        check_size(model_size)
        self.model_size = model_size
        self.quantization = quantization
        self.num_workers = num_workers
        self.cpu_threads = cpu_threads
        self.batch_size = batch_size
        self.kwargs = {"beam_size": 5, **kwargs}
        self._batched = None

    def _get_model(self) -> WhisperModel:
        # CTranslate2 ships its own CUDA runtime: ask it, not torch (a CPU-only
        # torch build would otherwise hide the GPU from faster-whisper).
        cuda = ctranslate2.get_cuda_device_count() > 0
        cpus = os.cpu_count() or 4
        workers = self.num_workers or (1 if cuda else min(4, max(1, cpus // 4)))
        threads = self.cpu_threads or max(1, cpus // workers)
        key = (self.model_size, self.quantization, workers, threads)
        if key not in _model_cache:
            if cuda:
                compute_type = "int8_float16" if self.quantization else "float16"
                _model_cache[key] = WhisperModel(
                    self.model_size, device="cuda", compute_type=compute_type, num_workers=workers
                )
            else:
                compute_type = "int8" if self.quantization else "float32"
                _model_cache[key] = WhisperModel(
                    self.model_size, device="cpu", compute_type=compute_type,
                    num_workers=workers, cpu_threads=threads,
                )
        return _model_cache[key]

    def detect_language(self, audio: np.ndarray) -> str:
        """Language code of a 16 kHz float32 signal (only the first 30 s are used)."""
        language, _, _ = self._get_model().detect_language(np.asarray(audio, dtype=np.float32))
        return language

    def _effective_batch_size(self) -> int:
        if self.batch_size is not None:
            return max(0, self.batch_size)
        return 16 if ctranslate2.get_cuda_device_count() > 0 else 0

    def batching_enabled(self) -> bool:
        """Whether the pipeline should hand segments over in batches (``transcribe_batch``)."""
        return self._effective_batch_size() > 0

    def _transcribe_array(self, audio: np.ndarray, language: str | None) -> str:
        segments, _ = self._get_model().transcribe(audio, language=language, **self.kwargs)
        return "".join(seg.text + " " for seg in segments)

    def transcribe_batch(
        self, audio: np.ndarray, spans: list[tuple[float, float]], language: str | None
    ) -> list[str]:
        """
        Transcribe several ``(start_sec, end_sec)`` spans of one 16 kHz float32
        signal with batched inference; returns one text per span.
        """
        if is_sinhala(language):
            return [sinhala(audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)]) for s, e in spans]
        model = self._get_model()
        if self._batched is None or self._batched[0] is not model:
            accepted = inspect.signature(BatchedInferencePipeline.transcribe).parameters
            self._batched = (model, BatchedInferencePipeline(model),
                             {k: v for k, v in self.kwargs.items() if k in accepted})
        _, pipe, kwargs = self._batched

        # Whisper sees at most 30 s per clip: split longer spans and re-join.
        pieces: list[tuple[float, float, int]] = []
        for i, (start, end) in enumerate(spans):
            while end - start > 30.0:
                pieces.append((start, start + 30.0, i))
                start += 30.0
            if end > start:
                pieces.append((start, end, i))

        # Batched output segments carry their clip's start as `seek`.
        fps = model.frames_per_second
        keys = [int(int(s * SAMPLE_RATE) / SAMPLE_RATE * fps) for s, _, _ in pieces]
        counts: dict[int, int] = {}
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
        texts: dict[int, list[str]] = {}
        clips = [{"start": s, "end": e} for (s, e, _), k in zip(pieces, keys) if counts[k] == 1]
        if clips:
            segments, _ = pipe.transcribe(
                audio, clip_timestamps=clips, language=language,
                batch_size=self._effective_batch_size() or 16, **kwargs,
            )
            for seg in segments:
                texts.setdefault(seg.seek, []).append(seg.text + " ")

        out: list[list[str]] = [[] for _ in spans]
        for (start, end, owner), key in zip(pieces, keys):
            if counts[key] == 1:
                out[owner].append("".join(texts.get(key, [])))
            else:  # two clips start on the same frame (overlapping speech): transcribe alone
                out[owner].append(
                    self._transcribe_array(audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)], language)
                )
        return ["".join(t) for t in out]

    def transcribe(self, audio: str | BinaryIO, language: str | None) -> str:
        if is_sinhala(language):
            return sinhala(audio)
        if not isinstance(audio, str):
            audio = to_array(audio)
        model = self._get_model()
        if language is not None and language not in model.supported_languages:
            raise ValueError(f"Language '{language}' is not supported by faster-whisper.")
        segments, _ = model.transcribe(audio, language=language, **self.kwargs)
        return "".join(seg.text + " " for seg in segments)
