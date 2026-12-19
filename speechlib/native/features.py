"""
Pure-numpy audio front-ends for the native (ONNX) backend.

* ``LogMelExtractor`` reproduces the Nemotron / NeMo log-mel features
  (pre-emphasis, centered STFT, Slaney mel bank, natural log) frame for frame,
  and can be fed incrementally so that streaming and offline diarization share
  one code path.
* ``speechbrain_fbank`` reproduces SpeechBrain's ``Fbank`` + sentence mean
  normalisation used by the ECAPA speaker-embedding model.
"""
from __future__ import annotations

import numpy as np

_LOG_GUARD = 2.0 ** -24


# ---------------------------------------------------------------------------
# Mel filter bank (Slaney scale + Slaney area normalisation, as librosa/NeMo)
# ---------------------------------------------------------------------------

def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


def slaney_mel_filters(n_fft: int, n_mels: int, sample_rate: int) -> np.ndarray:
    """Return a ``(n_fft // 2 + 1, n_mels)`` float32 filter matrix."""
    fft_freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sample_rate / 2), n_mels + 2)
    filter_freqs = _mel_to_hz(mel_pts)
    diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    fb *= 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    return fb.astype(np.float32)


def _frames(x: np.ndarray, frame_len: int, hop: int, n_frames: int) -> np.ndarray:
    """Strided (read-only) view of ``n_frames`` frames of ``x``."""
    return np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, frame_len), strides=(x.strides[0] * hop, x.strides[0]), writeable=False
    )


# ---------------------------------------------------------------------------
# Nemotron log-mel (128 bins, 10 ms hop)
# ---------------------------------------------------------------------------

class LogMelExtractor:
    """
    Incremental log-mel extractor matching ``NemotronAsrStreamingFeatureExtractor``.

    Frame ``t`` is centred on sample ``t * hop``; the signal is zero-padded by
    ``n_fft // 2`` at the start (``center=True``).  Pre-emphasis is applied
    continuously across pushes, so feeding audio in pieces yields exactly the
    features of a single pass over the whole signal.
    """

    def __init__(
        self,
        n_mels: int = 128,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        preemphasis: float = 0.97,
        block_frames: int = 2048,
    ):
        self.n_fft, self.hop = n_fft, hop_length
        self.preemphasis = preemphasis
        self.block_frames = block_frames
        win = np.hanning(win_length).astype(np.float32)  # symmetric == torch periodic=False
        pad = (n_fft - win_length) // 2
        self.window = np.pad(win, (pad, n_fft - win_length - pad))
        self.filters = slaney_mel_filters(n_fft, n_mels, sample_rate)
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(self.n_fft // 2, dtype=np.float32)  # centre padding
        self._buf_start = -(self.n_fft // 2)  # signal index of _buf[0]
        self._next_frame = 0
        self._last_sample = None
        self.num_samples = 0

    def _emphasize(self, x: np.ndarray) -> np.ndarray:
        if not self.preemphasis:
            return x
        prev = x[0] if self._last_sample is None else self._last_sample
        y = np.empty_like(x)
        y[0] = x[0] - (0.0 if self._last_sample is None else self.preemphasis * prev)
        y[1:] = x[1:] - self.preemphasis * x[:-1]
        self._last_sample = x[-1]
        return y

    def _compute(self, upto_frame: int) -> np.ndarray:
        """Compute frames ``[_next_frame, upto_frame)`` from the buffer."""
        out = []
        f = self._next_frame
        while f < upto_frame:
            n = min(self.block_frames, upto_frame - f)
            off = f * self.hop - self.n_fft // 2 - self._buf_start
            frames = _frames(self._buf[off:], self.n_fft, self.hop, n) * self.window
            power = np.abs(np.fft.rfft(frames, axis=-1)).astype(np.float32) ** 2
            out.append(np.log(power @ self.filters + _LOG_GUARD))
            f += n
        self._next_frame = upto_frame
        if not out:
            return np.zeros((0, self.filters.shape[1]), dtype=np.float32)
        return np.concatenate(out).astype(np.float32, copy=False)

    def push(self, samples: np.ndarray) -> np.ndarray:
        """Feed 16 kHz float32 samples; return every newly complete frame."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return np.zeros((0, self.filters.shape[1]), dtype=np.float32)
        self.num_samples += samples.size
        self._buf = np.concatenate([self._buf, self._emphasize(samples)])
        # frame t needs samples up to t*hop + n_fft//2 (exclusive)
        ready = (self.num_samples - self.n_fft // 2) // self.hop + 1 if self.num_samples >= self.n_fft // 2 else 0
        feats = self._compute(ready)
        self._trim()
        return feats

    def flush(self) -> np.ndarray:
        """
        End of signal: zero-pad and return the remaining valid frames.

        Like the reference extractor, the total number of valid frames is
        ``num_samples // hop`` (the final centred frame is dropped).
        """
        total = self.num_samples // self.hop
        if total <= self._next_frame:
            return np.zeros((0, self.filters.shape[1]), dtype=np.float32)
        self._buf = np.concatenate([self._buf, np.zeros(self.n_fft, dtype=np.float32)])
        feats = self._compute(total)
        self._trim()
        return feats

    def _trim(self) -> None:
        keep_from = self._next_frame * self.hop - self.n_fft // 2 - self._buf_start
        if keep_from > 0:
            self._buf = self._buf[keep_from:]
            self._buf_start += keep_from

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """Offline: features of a whole signal, shape ``(num_samples // hop, n_mels)``."""
        self.reset()
        feats = [self.push(audio), self.flush()]
        self.reset()
        return np.concatenate(feats)


# ---------------------------------------------------------------------------
# SpeechBrain Fbank (80 bins) + sentence mean normalisation
# ---------------------------------------------------------------------------

def speechbrain_fbank(
    audio: np.ndarray,
    filters: np.ndarray,
    n_fft: int = 400,
    hop_length: int = 160,
    top_db: float = 80.0,
    amin: float = 1e-10,
) -> np.ndarray:
    """
    Log-mel features as ``speechbrain.lobes.features.Fbank(n_mels=80)`` followed
    by sentence-level mean subtraction.

    ``filters`` is the ``(n_fft // 2 + 1, n_mels)`` matrix shipped with the
    ONNX model (``fbank-80x201-f32.bin`` is stored frequency-major, i.e. as
    201 rows of 80).  Returns ``(1 + len(audio) // hop_length, n_mels)`` float32.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    x = np.pad(audio, (n_fft // 2, n_fft // 2))
    n_frames = 1 + (x.size - n_fft) // hop_length
    window = (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)  # periodic Hamming
    power = np.abs(np.fft.rfft(_frames(x, n_fft, hop_length, n_frames) * window, axis=-1)).astype(np.float32) ** 2
    mel = power @ filters
    db = 10.0 * np.log10(np.maximum(mel, amin))
    db = np.maximum(db, db.max() - top_db)
    db -= db.mean(axis=0, keepdims=True)
    return db.astype(np.float32)
