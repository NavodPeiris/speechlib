"""Audio loading and resampling without torch / ffmpeg."""
from __future__ import annotations

from functools import lru_cache
from math import ceil, gcd

import numpy as np

SAMPLE_RATE = 16000


@lru_cache(maxsize=16)
def _sinc_table(up: int, down: int, zeros: int = 16, rolloff: float = 0.945) -> tuple[np.ndarray, int]:
    """
    Polyphase windowed-sinc filters for resampling by ``up / down``.

    Returns ``(table, half)`` where ``table[p]`` holds the ``2 * half + 1``
    taps applied around input sample ``(n * down) // up`` for output samples
    whose fractional position is ``p / up``.
    """
    scale = min(1.0, up / down) * rolloff
    half = int(ceil(zeros / scale))
    taps = np.arange(-half, half + 1, dtype=np.float64)
    frac = np.arange(up, dtype=np.float64)[:, None] / up
    t = taps[None, :] - frac  # distance (in input samples) from the output instant
    window = np.where(np.abs(t) <= half, np.cos(np.pi * t / (2 * half)) ** 2, 0.0)
    table = scale * np.sinc(scale * t) * window
    return table.astype(np.float32), half


def resample(x: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited resampling of a 1-D float signal."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or x.size == 0:
        return x
    g = gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    table, half = _sinc_table(up, down)
    taps = 2 * half + 1
    n_out = int(ceil(x.size * up / down))
    xp = np.pad(x, (half, half + 1 + down))
    out = np.empty(n_out, dtype=np.float32)
    # Outputs n0, n0 + up, n0 + 2*up ... use the same filter phase and inputs
    # `down` samples apart, so each group is one strided matrix-vector product.
    for n0 in range(min(up, n_out)):
        base0, phase = (n0 * down) // up, (n0 * down) % up
        count = len(range(n0, n_out, up))
        win = np.lib.stride_tricks.as_strided(
            xp[base0:], shape=(count, taps), strides=(xp.strides[0] * down, xp.strides[0]), writeable=False
        )
        out[n0::up] = win @ table[phase]
    return out


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load any file libsndfile reads (wav, flac, ogg, mp3 ...) as mono float32 at ``sample_rate``."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(data.mean(axis=1), sr, sample_rate)
