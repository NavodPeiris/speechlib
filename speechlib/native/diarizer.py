"""
Nemotron 3 Diarization (Streaming Sortformer) on ONNX Runtime.

Offline and streaming inference share one chunk loop; they differ only in the
chunk / look-ahead sizes and in the FIFO sizes of the speaker cache, exactly as
in the reference ``Nemotron3DiarizationForAudioFrameClassification``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..components.base import BaseDiarizer
from .audio import SAMPLE_RATE, load_audio
from .features import LogMelExtractor
from .runtime import create_session, default_providers, fetch, uses_cuda

REPO_ID = "onnx-community/Nemotron-3-Diarization-ONNX"
_VARIANTS = {
    "fp32": "onnx/model.onnx",
    "fp16": "onnx/model_fp16.onnx",
    "int8": "onnx/model_quantized.onnx",
    "q4": "onnx/model_q4.onnx",
    "q4f16": "onnx/model_q4f16.onnx",
}
SUBSAMPLING = 8          # mel frames per encoder frame
FRAME_SEC = 0.01         # one mel / logit frame
NUM_SPEAKERS = 8


@dataclass(frozen=True)
class ChunkConfig:
    """Sizes in encoder frames (80 ms)."""
    chunk_length: int
    right_context: int
    fifo_length: int
    update_period: int

    @property
    def latency_sec(self) -> float:
        return (self.chunk_length + self.right_context) * SUBSAMPLING * FRAME_SEC


# Offline: the checkpoint's config.json.  Streaming: processor_config.json modes
# with the streaming_config FIFO sizes.
OFFLINE = ChunkConfig(chunk_length=340, right_context=40, fifo_length=40, update_period=300)
STREAMING_MODES = {
    "low_latency": ChunkConfig(9, 4, 264, 222),         # 1.04 s
    "very_low_latency": ChunkConfig(6, 2, 264, 222),    # 0.64 s
    "ultra_low_latency": ChunkConfig(3, 1, 264, 222),   # 0.32 s
}


class _SpeakerCache:
    """Arrival-Order Speaker Cache + FIFO queue (numpy port of the reference, batch size 1)."""

    def __init__(
        self,
        fifo_length: int,
        update_period: int,
        cache_length: int = 264,
        silence_frames: int = 1,
        score_threshold: float = 0.25,
        latest_boost: float = 0.05,
        min_positive_rate: float = 0.5,
        strong_boost_rate: float = 0.75,
        weak_boost_rate: float = 1.5,
        num_speakers: int = NUM_SPEAKERS,
    ):
        self.fifo_length, self.update_period = fifo_length, update_period
        self.cache_length, self.silence_frames = cache_length, silence_frames
        self.score_threshold, self.latest_boost = score_threshold, latest_boost
        budget = cache_length // num_speakers - silence_frames
        self.min_positive = math.floor(budget * min_positive_rate)
        self.num_strong = math.floor(budget * strong_boost_rate)
        self.num_weak = math.floor(budget * weak_boost_rate)
        self.cache = None        # (n, hidden)
        self.cache_probs = None  # (n, speakers)
        self.fifo = None         # (m, hidden)
        self.compressed = False

    def embeds(self, hidden: int) -> np.ndarray:
        if self.cache is None:
            self.cache = np.zeros((0, hidden), np.float32)
            self.cache_probs = np.zeros((0, NUM_SPEAKERS), np.float32)
            self.fifo = np.zeros((0, hidden), np.float32)
        return np.concatenate([self.cache, self.fifo])

    def update(self, input_embeds: np.ndarray, logits: np.ndarray, silence: np.ndarray, num_chunk: int) -> None:
        nc, nf = len(self.cache), len(self.fifo)
        probs = _sigmoid(logits).reshape(-1, SUBSAMPLING, logits.shape[-1]).mean(axis=1)

        start = nc + nf
        fifo = np.concatenate([self.fifo, input_embeds[start : start + num_chunk]])
        popped = 0
        if len(fifo) > self.fifo_length:
            popped = min(max(self.update_period, len(fifo) - self.fifo_length), len(fifo))
        if popped:
            fifo_probs = np.concatenate([probs[nc : nc + nf], probs[start : start + num_chunk]])
            stored = self.cache_probs if self.compressed else probs[:nc]
            cache = np.concatenate([self.cache, fifo[:popped]])
            cache_probs = np.concatenate([stored, fifo_probs[:popped]])
            fifo = fifo[popped:]
            if len(cache) > self.cache_length:
                cache, cache_probs = self._compress(cache, cache_probs, silence)
                self.compressed = True
            self.cache, self.cache_probs = cache, cache_probs
        self.fifo = fifo

    def _frame_scores(self, probs: np.ndarray) -> np.ndarray:
        thr = self.score_threshold
        log_p = np.log(np.maximum(probs, thr))
        log_c = np.log(np.maximum(1.0 - probs, thr))
        scores = log_p - log_c + log_c.sum(axis=-1, keepdims=True) - math.log(0.5)
        speech = probs > 0.5
        scores[~speech] = -np.inf
        positive = scores > 0
        enough = positive.sum(axis=0, keepdims=True) >= self.min_positive
        scores[~positive & speech & enough] = -np.inf
        return scores

    @staticmethod
    def _boost(scores: np.ndarray, k: int, boost: float) -> np.ndarray:
        k = min(k, scores.shape[0])
        idx = np.argpartition(-scores, k - 1, axis=0)[:k]
        np.add.at(scores, (idx, np.arange(scores.shape[1])[None, :]), boost)
        return scores

    def _compress(self, embeds, probs, silence):
        n, spk = probs.shape
        scores = self._frame_scores(probs)
        scores[self.cache_length :] += self.latest_boost
        scores = self._boost(scores, self.num_strong, -2.0 * math.log(0.5))
        scores = self._boost(scores, self.num_weak, -math.log(0.5))
        scores = np.concatenate([scores, np.full((self.silence_frames, spk), np.inf, np.float32)])
        embeds = np.concatenate([embeds, silence[None, :]])
        probs = np.concatenate([probs, np.zeros((1, spk), probs.dtype)])

        scored = n + self.silence_frames
        sentinel = scored * spk
        flat = scores.T.reshape(-1)  # speaker-major, frames in order within a speaker
        top = np.argpartition(-flat, self.cache_length - 1)[: self.cache_length]
        top = np.where(np.isneginf(flat[top]), sentinel, top)
        top.sort()
        frames = np.where(top == sentinel, n, np.minimum(top % scored, n))
        return embeds[frames], probs[frames]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class _SegmentTracker:
    """Turns per-frame speaker activity into segments, incrementally."""

    def __init__(self, threshold: float, min_duration: float, merge_gap: float):
        self.threshold = threshold
        self.min_frames = int(round(min_duration / FRAME_SEC))
        self.gap_frames = int(round(merge_gap / FRAME_SEC))
        self.cursor = 0
        self.prev = np.zeros(NUM_SPEAKERS, bool)
        self.open: list[int | None] = [None] * NUM_SPEAKERS
        self.pending: list[tuple[int, int] | None] = [None] * NUM_SPEAKERS

    def _emit(self, spk: int, out: list) -> None:
        seg = self.pending[spk]
        self.pending[spk] = None
        if seg and seg[1] - seg[0] >= self.min_frames:
            out.append((round(seg[0] * FRAME_SEC, 2), round(seg[1] * FRAME_SEC, 2), f"SPEAKER_{spk:02d}"))

    def push(self, probs: np.ndarray) -> list[tuple[float, float, str]]:
        out: list = []
        active = probs > self.threshold
        padded = np.concatenate([self.prev[None, :], active])
        changes = np.diff(padded.astype(np.int8), axis=0)
        for spk in range(active.shape[1]):
            for i in np.flatnonzero(changes[:, spk]):
                frame = self.cursor + int(i)
                if changes[i, spk] > 0:  # speech starts
                    pend = self.pending[spk]
                    if pend and frame - pend[1] < self.gap_frames:
                        self.open[spk], self.pending[spk] = pend[0], None
                    else:
                        self._emit(spk, out)
                        self.open[spk] = frame
                else:  # speech ends
                    self.pending[spk], self.open[spk] = (self.open[spk], frame), None
        self.cursor += len(active)
        if len(active):
            self.prev = active[-1].copy()
        for spk, pend in enumerate(self.pending):
            if pend and self.cursor - pend[1] >= self.gap_frames:
                self._emit(spk, out)
        return sorted(out)

    def flush(self) -> list[tuple[float, float, str]]:
        out: list = []
        for spk in range(NUM_SPEAKERS):
            if self.open[spk] is not None:
                self._emit(spk, out)  # close the pending one first
                self.pending[spk], self.open[spk] = (self.open[spk], self.cursor), None
            self._emit(spk, out)
        self.prev[:] = False
        return sorted(out)


class _ChunkRunner:
    """Feeds mel frames to the model chunk by chunk, carrying the speaker cache."""

    def __init__(self, session, cfg: ChunkConfig):
        self.session, self.cfg = session, cfg
        self.cache = _SpeakerCache(cfg.fifo_length, cfg.update_period)
        self.mels = np.zeros((0, 128), np.float32)
        self.offset = 0  # encoder frame index of self.mels[0]
        self.next_chunk = 0  # encoder frame index of the next chunk start

    def _step(self, start: int, end: int, ctx_end: int) -> np.ndarray:
        lo = (start - self.offset) * SUBSAMPLING
        hi = min((ctx_end - self.offset) * SUBSAMPLING, len(self.mels))
        feats = self.mels[lo:hi]
        cached = self.cache.embeds(512)
        n_embed = -(-len(feats) // SUBSAMPLING)
        # the graph's mask is at the encoder frame rate and spans cache + chunk
        mask = np.ones((1, len(cached) + n_embed), np.int64)
        logits, chunk_embeds, silence = self.session.run(
            None,
            {"input_features": feats[None], "cached_embeds": cached[None], "attention_mask": mask},
        )
        logits, chunk_embeds = logits[0], chunk_embeds[0]
        if chunk_embeds.shape[0] != n_embed:
            raise RuntimeError(f"unexpected chunk_embeds length {chunk_embeds.shape[0]} (expected {n_embed})")
        num_chunk = end - start
        self.cache.update(np.concatenate([cached, chunk_embeds]), logits, silence, num_chunk)
        a = len(cached) * SUBSAMPLING
        return logits[a : a + num_chunk * SUBSAMPLING]

    def push(self, mels: np.ndarray, final: bool = False) -> np.ndarray:
        """Append mel frames; return logits of every chunk that became computable."""
        self.mels = np.concatenate([self.mels, mels])
        out = []
        total = -(-(self.offset * SUBSAMPLING + len(self.mels)) // SUBSAMPLING) if final else \
            (self.offset * SUBSAMPLING + len(self.mels)) // SUBSAMPLING
        while self.next_chunk < total:
            start = self.next_chunk
            end = min(start + self.cfg.chunk_length, total)
            ctx_end = min(end + self.cfg.right_context, total)
            if not final and (end - start < self.cfg.chunk_length or ctx_end - end < self.cfg.right_context):
                break
            out.append(self._step(start, end, ctx_end))
            self.next_chunk = end
        drop = self.next_chunk - self.offset
        if drop > 0:
            self.mels = self.mels[drop * SUBSAMPLING :]
            self.offset = self.next_chunk
        if not out:
            return np.zeros((0, NUM_SPEAKERS), np.float32)
        return np.concatenate(out)


class StreamingSession:
    """
    Live diarization: push 16 kHz mono float32 audio as it arrives and get back
    speaker segments as soon as they are final.

    Segment times are seconds from the start of the stream.
    """

    def __init__(self, session, cfg: ChunkConfig, threshold: float, min_duration: float, merge_gap: float):
        self._mel = LogMelExtractor()
        self._runner = _ChunkRunner(session, cfg)
        self._tracker = _SegmentTracker(threshold, min_duration, merge_gap)
        self._emitted = 0
        self.latency_sec = cfg.latency_sec

    def push(self, samples: np.ndarray) -> list[tuple[float, float, str]]:
        logits = self._runner.push(self._mel.push(samples))
        return self._track(logits)

    def flush(self) -> list[tuple[float, float, str]]:
        total = self._mel.num_samples // self._mel.hop
        logits = self._runner.push(self._mel.flush(), final=True)
        segs = self._track(logits, limit=total)
        return segs + self._tracker.flush()

    def _track(self, logits: np.ndarray, limit: int | None = None):
        if limit is not None:
            logits = logits[: max(0, limit - self._emitted)]
        self._emitted += len(logits)
        return self._tracker.push(_sigmoid(logits))


class NemotronDiarizer(BaseDiarizer):
    """
    Speaker diarization with NVIDIA Nemotron 3 Diarization (up to 8 speakers)
    on ONNX Runtime — no torch, no NeMo.

    Parameters
    ----------
    precision : str
        ``"auto"`` (default): ``"fp16"`` on a CUDA GPU (needs
        ``onnxruntime-gpu``), else ``"fp32"``.  Explicit variants:
        ``"fp32"`` (~400 MB, matches the reference PyTorch model exactly),
        ``"fp16"`` (~200 MB, GPU), ``"int8"`` (~120 MB; within ~0.03
        probability of fp32 but not faster on every CPU), ``"q4"``, ``"q4f16"``.
    threshold : float
        Speaker-activity probability above which a frame counts as speech.
    min_duration : float
        Drop segments shorter than this many seconds.
    merge_gap : float
        Merge consecutive segments of one speaker separated by less than this
        many seconds.
    model_path : str | None
        Local ``.onnx`` file to use instead of downloading (its external
        ``.onnx_data`` file must sit next to it).
    providers : list[str] | None
        ONNX Runtime execution providers (default: CUDA/CoreML when available,
        else CPU).
    threads : int | None
        Intra-op threads for ONNX Runtime (default: runtime's choice).
    """

    def __init__(
        self,
        precision: str = "auto",
        threshold: float = 0.5,
        min_duration: float = 0.2,
        merge_gap: float = 0.3,
        model_path: str | None = None,
        providers: list[str] | None = None,
        threads: int | None = None,
    ):
        if model_path is None and precision != "auto" and precision not in _VARIANTS:
            raise ValueError(f"precision must be 'auto' or one of {sorted(_VARIANTS)}, got {precision!r}")
        self.precision = precision
        self.threshold, self.min_duration, self.merge_gap = threshold, min_duration, merge_gap
        self.model_path, self.providers, self.threads = model_path, providers, threads
        self._session = None

    def _open(self, precision: str):
        onnx_file = _VARIANTS[precision]
        path = fetch(REPO_ID, [onnx_file, onnx_file + "_data"])[0]
        return create_session(path, self.providers, self.threads)

    def _get_session(self):
        if self._session is None:
            if self.model_path is not None:
                self._session = create_session(self.model_path, self.providers, self.threads)
            elif self.precision == "auto":
                wants_cuda = "CUDAExecutionProvider" in (self.providers or default_providers())
                session = self._open("fp16") if wants_cuda else None
                if session is None or not uses_cuda(session):  # no usable GPU: fp16 is slow on CPU
                    session = self._open("fp32")
                self._session = session
            else:
                self._session = self._open(self.precision)
        return self._session

    def stream(self, mode: str = "low_latency") -> StreamingSession:
        """
        Open an incremental session.

        ``mode`` is ``low_latency`` (1.04 s), ``very_low_latency`` (0.64 s) or
        ``ultra_low_latency`` (0.32 s) for live audio, or ``offline``
        (30.4 s chunks): highest accuracy and ~15x less compute, for audio
        that is already recorded.
        """
        if mode == "offline":
            cfg = OFFLINE
        elif mode in STREAMING_MODES:
            cfg = STREAMING_MODES[mode]
        else:
            raise ValueError(f"mode must be 'offline' or one of {sorted(STREAMING_MODES)}, got {mode!r}")
        return StreamingSession(self._get_session(), cfg, self.threshold, self.min_duration, self.merge_gap)

    def iter_segments(self, audio: np.ndarray, mode: str = "offline"):
        """
        Yield ``(start, end, speaker)`` for a 16 kHz signal as soon as each
        segment is final, instead of after the whole signal is processed.
        With ``mode="offline"`` the segments are identical to ``diarize``.
        """
        session = self.stream(mode)
        step = SAMPLE_RATE * 5
        for i in range(0, len(audio), step):
            yield from session.push(audio[i : i + step])
        yield from session.flush()

    def speaker_probs(self, audio: np.ndarray) -> np.ndarray:
        """Per-frame (10 ms) speaker activity probabilities of a whole 16 kHz signal, shape ``(T, 8)``."""
        mels = LogMelExtractor()(audio)
        runner = _ChunkRunner(self._get_session(), OFFLINE)
        return _sigmoid(runner.push(mels, final=True)[: len(mels)])

    def diarize_array(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        tracker = _SegmentTracker(self.threshold, self.min_duration, self.merge_gap)
        segs = tracker.push(self.speaker_probs(audio)) + tracker.flush()
        return sorted(segs)

    def diarize(self, file: str) -> list[tuple[float, float, str]]:
        return self.diarize_array(load_audio(file, SAMPLE_RATE))
