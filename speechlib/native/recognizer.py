"""SpeechBrain ECAPA-TDNN speaker recognition on ONNX Runtime."""
from __future__ import annotations

import os

import numpy as np

from ..components.base import BaseRecognizer
from .audio import SAMPLE_RATE, load_audio
from .features import speechbrain_fbank
from .runtime import create_session, fetch

REPO_ID = "vedk00/ecapa-voxceleb-speaker-embedding-onnx"
_MODEL_FILE = "model/ecapa-speaker-v1.onnx"
_FBANK_FILE = "model/fbank-80x201-f32.bin"
_AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


class EcapaRecognizer(BaseRecognizer):
    """
    Speaker recognition with the SpeechBrain ECAPA-VoxCeleb embedding model on
    ONNX Runtime — the same weights as ``SpeechBrainRecognizer``, without torch.

    Reference voices are embedded once per ``voices_folder`` and cached.  For
    each diarized speaker, up to ``max_seconds`` of its speech is embedded and
    averaged, then compared by cosine similarity against every known speaker.

    Parameters
    ----------
    threshold : float
        Minimum cosine similarity for a match (SpeechBrain's verification
        default is 0.25); below it the speaker is ``"unknown"``.
    max_seconds : float
        Speech per diarized speaker used for matching.
    min_segment : float
        Ignore diarized segments shorter than this many seconds.
    model_path, fbank_path : str | None
        Local model files to use instead of downloading.
    providers, threads
        ONNX Runtime execution providers and intra-op thread count.
    """

    def __init__(
        self,
        threshold: float = 0.25,
        max_seconds: float = 60.0,
        min_segment: float = 0.5,
        model_path: str | None = None,
        fbank_path: str | None = None,
        providers: list[str] | None = None,
        threads: int | None = None,
    ):
        self.threshold, self.max_seconds, self.min_segment = threshold, max_seconds, min_segment
        self.model_path, self.fbank_path = model_path, fbank_path
        self.providers, self.threads = providers, threads
        self._session = None
        self._filters = None
        self._refs: dict[str, dict[str, np.ndarray]] = {}
        self._audio: tuple[str, float, np.ndarray] | None = None

    def _load(self):
        if self._session is None:
            model, fbank = self.model_path, self.fbank_path
            if model is None or fbank is None:
                fetched = fetch(REPO_ID, [_MODEL_FILE, _FBANK_FILE])
                model, fbank = model or fetched[0], fbank or fetched[1]
            self._filters = np.fromfile(fbank, dtype=np.float32).reshape(201, 80)
            self._session = create_session(model, self.providers, self.threads)
        return self._session

    def prepare(self, voices_folder: str) -> None:
        self.reference_embeddings(voices_folder)

    def embed(self, audio: np.ndarray) -> np.ndarray:
        """L2-normalised 192-d embedding of a 16 kHz mono signal."""
        session = self._load()
        feats = speechbrain_fbank(audio, self._filters)
        out = session.run(None, {"features": feats[None], "feature_lens": np.ones(1, np.float32)})[0][0]
        return _normalize(out)

    def reference_embeddings(self, voices_folder: str) -> dict[str, np.ndarray]:
        """One averaged, normalised embedding per sub-folder of ``voices_folder`` (cached)."""
        key = os.path.abspath(voices_folder)
        if key not in self._refs:
            refs = {}
            for speaker in sorted(os.listdir(voices_folder)):
                folder = os.path.join(voices_folder, speaker)
                if not os.path.isdir(folder):
                    continue
                embs = [
                    self.embed(load_audio(os.path.join(folder, f), SAMPLE_RATE))
                    for f in sorted(os.listdir(folder))
                    if os.path.splitext(f)[1].lower() in _AUDIO_EXT
                ]
                if embs:
                    refs[speaker.split(".")[0]] = _normalize(np.mean(embs, axis=0))
            self._refs[key] = refs
        return self._refs[key]

    def _file_audio(self, file_name: str) -> np.ndarray:
        mtime = os.path.getmtime(file_name)
        if self._audio is None or self._audio[:2] != (file_name, mtime):
            self._audio = (file_name, mtime, load_audio(file_name, SAMPLE_RATE))
        return self._audio[2]

    def speaker_embedding(self, audio: np.ndarray, segments: list) -> np.ndarray | None:
        """Duration-weighted mean embedding of the longest segments, up to ``max_seconds``."""
        spans = sorted(
            ((float(s[0]), float(s[1])) for s in segments if float(s[1]) - float(s[0]) >= self.min_segment),
            key=lambda se: se[0] - se[1],
        )
        embs, weights, used = [], [], 0.0
        for start, end in spans:
            if used >= self.max_seconds:
                break
            end = min(end, start + self.max_seconds - used)
            clip = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
            if clip.size < SAMPLE_RATE * self.min_segment:
                continue
            embs.append(self.embed(clip))
            weights.append(end - start)
            used += end - start
        if not embs:
            return None
        return _normalize(np.average(embs, axis=0, weights=weights))

    def recognize(self, file_name: str, voices_folder: str, segments: list, identified: list) -> str:
        refs = self.reference_embeddings(voices_folder)
        emb = self.speaker_embedding(self._file_audio(file_name), segments)
        if emb is None or not refs:
            return "unknown"
        scores = sorted(((float(emb @ ref), name) for name, ref in refs.items()), reverse=True)
        for score, name in scores:
            if score < self.threshold:
                break
            if name not in identified:
                return name
        return "unknown"
