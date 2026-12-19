from functools import lru_cache

_MODEL_ID = "Ransaka/whisper-tiny-sinhala-20k-8k-steps-v2"


@lru_cache(maxsize=1)
def _pipeline():
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model=_MODEL_ID)


def whisper_sinhala(file):
    return _pipeline()(file)["text"]
