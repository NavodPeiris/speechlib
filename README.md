# Recall.ai - Meeting Transcription API

If you’re looking for a transcription API for meetings, consider checking out [Recall.ai](https://www.recall.ai/?utm_source=github&utm_medium=sponsorship&utm_campaign=speechlib), an API that works with Zoom, Google Meet, Microsoft Teams, and more.
Recall.ai diarizes by pulling the speaker data and separate audio streams from the meeting platforms, which means 100% accurate speaker diarization with actual speaker names.

# Speechlib

<p align="center">
  <img src="https://github.com/NavodPeiris/speechlib/blob/main/transcript.png?raw=true" width="700"/>
</p>

<p align="center">
    <a href="./LICENSE"><img src="https://img.shields.io/github/license/NavodPeiris/speechlib"></a>
    <a href="https://github.com/NavodPeiris/speechlib/releases"><img src="https://img.shields.io/github/v/release/NavodPeiris/speechlib?color=ffa"></a>
    <a href="support os"><img src="https://img.shields.io/badge/os-linux%2C%20win%2C%20mac-pink.svg"></a>
    <a href=""><img src="https://img.shields.io/badge/python-3.8+-aff.svg"></a>
    <a href="https://github.com/NavodPeiris/speechlib/issues"><img src="https://img.shields.io/github/issues/NavodPeiris/speechlib?color=9cc"></a>
    <a href="https://github.com/NavodPeiris/speechlib/stargazers"><img src="https://img.shields.io/github/stars/NavodPeiris/speechlib?color=ccf"></a>
    <a href="https://pypi.org/project/speechlib/"><img src="https://static.pepy.tech/badge/speechlib"></a>
</p>

Speechlib is a Python library that unifies speaker diarization, speaker recognition, and transcription into a single pipeline, producing transcripts with speaker names and time tags.

> [!NOTE]
> **Desktop app coming soon.** A Speechlib desktop app is in development, for creating transcripts with speaker names without writing any code. Watch this repository's [releases](https://github.com/NavodPeiris/speechlib/releases) to hear when it's available.

[![Try Speechlib v2: Diarization & Transcription on Socialistic](https://socialistic.ai/api/embed/speechlib-2b651e?lang=en)](https://socialistic.ai/en/skill/speechlib-2b651e?utm_source=github&utm_medium=readme&utm_campaign=20261209-audio-transcription&utm_content=badge)

[Try Speechlib v2 online](https://socialistic.ai/en/skill/speechlib-2b651e?utm_source=github&utm_medium=readme&utm_campaign=20261209-audio-transcription&utm_content=hyperlink) with an interview recording to get speaker-labelled transcripts with timestamps in `.txt`, `.json`, or `.srt` format. This hosted demo runs on CPU and requires a Hugging Face token with access to the gated `pyannote` models.

---

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [GPU Execution](#gpu-execution)
- [Quick Start](#quick-start)
- [Pipeline Parameters](#pipeline-parameters)
- [Streaming Transcripts: `pipeline.stream()`](#streaming-transcripts-pipelinestream)
- [ASR Backends](#asr-backends)
- [Diarization](#diarization)
- [Live Diarization](#live-diarization)
- [Speaker Recognition](#speaker-recognition)
- [Customizing the Pipeline](#customizing-the-pipeline)
- [Examples](#examples)
- [Output Format](#output-format)
- [Audio Preprocessing](#audio-preprocessing)
- [Supported Languages](#supported-languages)
- [Performance](#performance)
- [Citation](#citation)

---

## Requirements

- Python 3.10 or greater
- ffmpeg installed

> **Windows users:** Run your IDE as administrator to avoid `OSError: [WinError 1314] A required privilege is not held by the client`.

---

## Installation

`pip install speechlib` installs the pipeline, `FasterWhisperASR`, and the native ONNX diarizer and recognizer. It does not install PyTorch. Every other backend is an extra:

| Extra                 | Adds                                                  | Pulls in                        |
| --------------------- | ----------------------------------------------------- | ------------------------------- |
| _(none)_              | `Pipeline`, `FasterWhisperASR`, `NemotronDiarizer`, `EcapaRecognizer` | faster-whisper, onnxruntime     |
| `speechlib[pyannote]`    | `PyAnnoteDiarizer`                                    | pyannote.audio, torch           |
| `speechlib[speechbrain]` | `SpeechBrainRecognizer`                               | speechbrain, torch              |
| `speechlib[whisper]`     | `WhisperASR`, `CustomWhisperASR`                      | openai-whisper, torch           |
| `speechlib[huggingface]` | `HuggingFaceASR`                                      | transformers, accelerate, torch |
| `speechlib[assemblyai]`  | `AssemblyAIASR`                                       | assemblyai                      |
| `speechlib[sinhala]`     | Sinhala (`language="si"`) with any Whisper backend    | transformers, torch             |
| `speechlib[native-gpu]`  | GPU for `NemotronDiarizer` and `EcapaRecognizer`      | onnxruntime-gpu, CUDA 12, cuDNN 9 |
| `speechlib[all]`         | Everything except `native-gpu`                        |                                 |

```bash
# native backend + faster-whisper, no torch
pip install speechlib

# classic pyannote + SpeechBrain pipeline
pip install "speechlib[pyannote,speechbrain]"

# everything (what `pip install speechlib` installed before 3.0)
pip install "speechlib[all]"

# torch-based extras with GPU-enabled torch (use the index URL that matches your CUDA driver)
pip install "speechlib[all]" --extra-index-url https://download.pytorch.org/whl/cu126
```

Using a backend whose extra is missing raises an error that names the extra to install.

> **Upgrading from 2.x:** `pip install speechlib` no longer installs torch, pyannote, SpeechBrain, openai-whisper, transformers or AssemblyAI. Install `speechlib[all]`, or only the extras you use. The Python API has not changed.

> if this error occured: `hf_hub_download() got an unexpected keyword argument 'use_auth_token'`. then run `pip install --force-reinstall huggingface-hub==0.36.0`

### Native backend (ONNX Runtime)

The native diarizer and speaker recognizer (`NemotronDiarizer`, `EcapaRecognizer`) run on ONNX Runtime instead of PyTorch, pyannote, or SpeechBrain, and need no Hugging Face token. The CPU build comes with the core install. For a GPU:

```bash
# CPU: nothing extra needed (`speechlib[native]` also works)
pip install speechlib

# NVIDIA GPU: CUDA 12 and cuDNN 9 are installed from pip, no system CUDA needed
pip install "speechlib[native-gpu]"
# faster-whisper also installs the CPU-only `onnxruntime`, which silently hides the GPU build. Replace it:
pip uninstall -y onnxruntime onnxruntime-gpu
pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"
```

Check that the GPU is visible. The output should include `CUDAExecutionProvider`:

```bash
python -c "import onnxruntime as o; print(o.get_available_providers())"
```

> `onnxruntime` and `onnxruntime-gpu` install the same module, and whichever was installed last wins. When the CPU build is hiding the GPU build, speechlib prints a `RuntimeWarning` with the fix above. To switch from GPU back to CPU, uninstall both and install `onnxruntime`.

Models are downloaded from the Hugging Face Hub on first use and cached:

| Component          | Model                                                                                                                       | Size                          |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| `NemotronDiarizer` | [onnx-community/Nemotron-3-Diarization-ONNX](https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX)             | ~200 MB (GPU) / ~400 MB (CPU) |
| `EcapaRecognizer`  | [vedk00/ecapa-voxceleb-speaker-embedding-onnx](https://huggingface.co/vedk00/ecapa-voxceleb-speaker-embedding-onnx)         | ~80 MB                        |

### Dependencies

Core:

```
"faster-whisper>=1.2.1",
"huggingface-hub==0.36.0",
"numpy==1.26.4",
"pydub>=0.25.1",
"soundfile>=0.13.1",
```

The extras' exact pins are in [pyproject.toml](pyproject.toml).

---

## GPU Execution

Each part of the pipeline picks the GPU on its own when one is available:

| Component                            | Uses the GPU when                                                                                                                    |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `FasterWhisperASR`                   | CTranslate2 finds a CUDA device (CUDA 12 + cuDNN 9). Works even with a CPU-only PyTorch build.                                     |
| `NemotronDiarizer`, `EcapaRecognizer` | `speechlib[native-gpu]` is installed. The diarizer then switches to its fp16 model automatically.                                     |
| `PyAnnoteDiarizer`, `SpeechBrainRecognizer`, `WhisperASR`, `HuggingFaceASR` | PyTorch is installed with CUDA (see the `--extra-index-url` install above).                    |

On a GPU, `FasterWhisperASR` also transcribes segments in batches (16 at a time by default), which is several times faster than one segment at a time. See [Performance](#performance).

---

## Quick Start

Requires `pip install "speechlib[pyannote]"`.

```python
import os
from speechlib import Pipeline, PyAnnoteDiarizer, FasterWhisperASR

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(
        access_token=os.environ["HF_TOKEN"],
        min_speakers=1,
        max_speakers=2,
    ),
    asr_model=FasterWhisperASR("turbo"),
    language=None,          # None = auto-detect
    log_folder="logs",
    output_format="both",   # "txt", "json", or "both"
)

segments = pipeline.run("interview.wav")
```

### Quick Start: native backend (no Hugging Face token)

Works with the core `pip install speechlib`. Add `speechlib[native-gpu]` for a GPU.

```python
from speechlib import Pipeline, FasterWhisperASR
from speechlib.native import NemotronDiarizer, EcapaRecognizer

pipeline = Pipeline(
    diarization_model=NemotronDiarizer(),              # up to 8 speakers
    speaker_recognition_model=EcapaRecognizer(),       # optional
    asr_model=FasterWhisperASR("turbo"),
    voices_folder="voices",                            # optional, see Speaker Recognition
    log_folder="logs",
    output_format="both",
)

segments = pipeline.run("interview.wav")       # whole file, then return everything

for seg in pipeline.stream("interview.wav"):   # or: get each segment as soon as it is ready
    print(f"[{seg['start_time']:.2f}-{seg['end_time']:.2f}] {seg['speaker']}: {seg['text']}")
```

---

## Pipeline Parameters

| Parameter                   | Type                     | Default  | Description                                                                    |
| --------------------------- | ------------------------ | -------- | ------------------------------------------------------------------------------ |
| `diarization_model`         | `BaseDiarizer`           | required | Diarization backend instance                                                   |
| `asr_model`                 | `BaseASR`                | required | ASR backend instance                                                           |
| `speaker_recognition_model` | `BaseRecognizer \| None` | `None`   | Speaker recognition backend; omit to use anonymous `SPEAKER_XX` tags           |
| `language`                  | `str \| None`            | `None`   | BCP-47 language code (e.g. `"en"`, `"fr"`), or `None` for auto-detection       |
| `voices_folder`             | `str \| None`            | `None`   | Root directory of per-speaker reference recordings (see structure below)       |
| `log_folder`                | `str`                    | `"logs"` | Output directory for transcript files                                          |
| `output_format`             | `str`                    | `"both"` | `"txt"`, `"json"`, or `"both"`                                                 |
| `verbose`                   | `bool`                   | `False`  | Print per-segment progress and stage timings                                   |
| `srt`                       | `bool`                   | `False`  | Also write an SRT subtitle file                                                |
| `workers`                   | `int \| None`            | `None`   | Threads for parallel transcription. `None` = `cpu_count - 1`, `1` = sequential |

---

## Streaming Transcripts: `pipeline.stream()`

`pipeline.run(file)` diarizes the whole file, then transcribes, then returns. `pipeline.stream(file)` is a generator: it diarizes in a background thread, starts transcribing each segment as soon as the diarizer finalizes it, and yields segments in order while the rest of the file is still being processed.

```python
for seg in pipeline.stream("interview.wav"):
    print(seg["speaker"], seg["text"])       # same dict as run() returns
# transcript files (txt / json / srt) are written once the loop finishes
```

- **First results come early.** With `NemotronDiarizer`, segments reach transcription after the first ~30 s of audio is diarized, typically 1–2 s after the call. Other diarizers work too, but they finish the whole file before the first segment is yielded.
- **Language is detected once.** If `language=None` and the ASR model supports it (`FasterWhisperASR`), the language is detected once from the first 30 s and used for every segment. For audio that switches languages, set `language` or use `run()`, which detects per segment.
- **Speaker names wait for enough audio.** With a speaker recognizer, each speaker is named once `recognition_min_seconds` (default 10) of their speech has been diarized, so the first yield can wait for that.
- **The input file is not modified.** It is read as is (wav, flac, ogg, mp3). `run()`, by contrast, converts it to mono 16-bit WAV in place.

---

## ASR Backends

### FasterWhisperASR _(recommended)_

CTranslate2-based faster-whisper. Lowest memory, fastest inference.

```python
from speechlib import FasterWhisperASR

FasterWhisperASR(
    model_size="turbo",       # tiny, base, small, medium, large, large-v1/v2/v3, turbo, large-v3-turbo
    quantization=False,       # True = int8 quantization (less memory, faster on CPU/GPU)
    num_workers=None,         # parallel model replicas; None = up to 4 on CPU, 1 on GPU
    cpu_threads=None,         # threads per worker on CPU; None = cores split across workers
    batch_size=None,          # segments per batched pass; None = 16 on GPU, off on CPU; 0 = off
    beam_size=5,              # any whisper.transcribe kwarg accepted
)
```

- **CPU:** several workers transcribe segments truly in parallel. Each worker holds its own copy of the model, so lower `num_workers` for large models on machines with little RAM.
- **GPU:** segments are transcribed in batches. Lower `batch_size` if you run out of GPU memory with large models.

### WhisperASR

OpenAI Whisper. Requires `speechlib[whisper]`.

```python
from speechlib import WhisperASR

WhisperASR(
    model_size="turbo",
    temperature=0.0,          # any whisper.transcribe kwarg accepted
)
```

### CustomWhisperASR

Local fine-tuned Whisper checkpoint. Requires `speechlib[whisper]`.

```python
from speechlib import CustomWhisperASR

CustomWhisperASR(model_path="/path/to/model.pt")
```

### HuggingFaceASR

Any HuggingFace `automatic-speech-recognition` model. Requires `speechlib[huggingface]`.

```python
from speechlib import HuggingFaceASR

HuggingFaceASR("distil-whisper/distil-small.en")
```

### AssemblyAIASR

AssemblyAI cloud transcription. Requires `speechlib[assemblyai]`.

```python
from speechlib import AssemblyAIASR
import assemblyai as aai

AssemblyAIASR(
    api_key="your_assemblyai_key",
    speech_model=aai.SpeechModel.nano,   # optional, defaults to nano
)
```

---

## Diarization

### PyAnnoteDiarizer

Requires `speechlib[pyannote]` and a HuggingFace token with access to `pyannote/speaker-diarization@2.1` and `pyannote/segmentation`.

```python
from speechlib import PyAnnoteDiarizer

# Variable speaker count
PyAnnoteDiarizer(
    access_token="hf_...",
    min_speakers=1,
    max_speakers=4,
)

# Exact speaker count (more accurate when known)
PyAnnoteDiarizer(
    access_token="hf_...",
    num_speakers=2,
)
```

### NemotronDiarizer _(native)_

[NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (Streaming Sortformer) on ONNX Runtime. It detects up to 8 speakers, including overlapping speech, without a speaker count, and needs no Hugging Face token. Included in the core install; `speechlib[native-gpu]` runs it on a GPU.

```python
from speechlib.native import NemotronDiarizer

NemotronDiarizer(
    precision="auto",     # "auto" = fp16 on GPU, fp32 on CPU; or "fp32", "fp16", "int8", "q4", "q4f16"
    threshold=0.5,        # speaker-activity probability that counts as speech
    min_duration=0.2,     # drop segments shorter than this (seconds)
    merge_gap=0.3,        # merge a speaker's segments separated by less than this (seconds)
    model_path=None,      # local .onnx file instead of downloading (keep its .onnx_data next to it)
    providers=None,       # ONNX Runtime providers; None = CUDA if available, else CPU
    threads=None,         # ONNX Runtime CPU threads
)
```

`precision="int8"` is a smaller download (~120 MB) and stays within ~0.03 probability of fp32, but it is not faster on every CPU. Without a pipeline, use `diarize(path)`, `diarize_array(audio)`, or `iter_segments(audio)` (yields each segment as soon as it is final).

> The Nemotron 3 Diarization weights are licensed under the [OpenMDW License 1.1](https://openmdw.ai/license/1-1/) (commercial use allowed).

---

## Live Diarization

`NemotronDiarizer.stream()` diarizes audio as it arrives, for example from a microphone or a call, and returns each speaker segment once it is final. Feed it 16 kHz mono float32 samples in chunks of any size:

```python
from speechlib.native import NemotronDiarizer, load_audio

diarizer = NemotronDiarizer()
session = diarizer.stream("low_latency")

for packet in audio_packets():                    # e.g. 100 ms numpy arrays from your audio source
    for start, end, speaker in session.push(packet):
        print(f"{speaker}: {start:.2f}-{end:.2f}")

for start, end, speaker in session.flush():       # end of stream
    print(f"{speaker}: {start:.2f}-{end:.2f}")
```

| Mode                | Input latency | Use for                                                      |
| ------------------- | ------------- | ------------------------------------------------------------ |
| `ultra_low_latency` | 0.32 s        | live audio                                                   |
| `very_low_latency`  | 0.64 s        | live audio                                                   |
| `low_latency`       | 1.04 s        | live audio (default)                                         |
| `offline`           | 30.4 s        | recorded audio: most accurate and ~15x less compute          |

Segment times are seconds from the start of the stream. `load_audio(path)` loads any file as 16 kHz mono float32, which is handy for simulating a stream from a file. Lower-latency modes need more compute; on CPU, `low_latency` runs about 2x faster than real time, and on a GPU about 40x.

---

## Speaker Recognition

Provide a `voices_folder` with one subfolder per known speaker containing `.wav` reference recordings. The recognizer maps diarization tags to real names.

```
voices_folder/
├── alice/
│   └── alice_sample.wav
└── bob/
    └── bob_sample.wav
```

`SpeechBrainRecognizer` requires `speechlib[speechbrain]`. `EcapaRecognizer` (below) runs the same model without PyTorch.

```python
from speechlib import SpeechBrainRecognizer

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(access_token="hf_..."),
    speaker_recognition_model=SpeechBrainRecognizer("speechbrain/spkrec-ecapa-voxceleb"),
    asr_model=FasterWhisperASR("turbo"),
    voices_folder="voices",
    ...
)
```

If `voices_folder` is not provided, speakers are labelled `SPEAKER_00`, `SPEAKER_01`, etc.

### EcapaRecognizer _(native)_

The same SpeechBrain ECAPA-VoxCeleb model as `SpeechBrainRecognizer`, on ONNX Runtime and without PyTorch (same embeddings, cosine similarity 1.000). It is also faster: reference voices are embedded once and cached, and each diarized speaker is matched once on up to `max_seconds` of their speech, instead of every segment being compared against every reference file.

```python
from speechlib.native import EcapaRecognizer

EcapaRecognizer(
    threshold=0.25,       # minimum cosine similarity for a match, otherwise "unknown"
    max_seconds=60.0,     # speech per diarized speaker used for matching
    min_segment=0.5,      # ignore segments shorter than this (seconds)
)
```

Reference recordings in `voices_folder` can be `.wav`, `.flac`, `.ogg` or `.mp3`.

---

## Customizing the Pipeline

You can plug in any diarization, recognition, or ASR backend by subclassing the abstract base classes. All provider-specific parameters go in `__init__`; the pipeline calls the abstract method at runtime.

### Custom ASR

```python
from speechlib import BaseASR

class MyASR(BaseASR):
    def __init__(self, model_path: str):
        self.model = load_my_model(model_path)   # your own loading logic

    def transcribe(self, audio, language):
        # audio is either a file path (str) or a BytesIO buffer
        return self.model.infer(audio, lang=language)
```

### Custom Diarizer

```python
from speechlib import BaseDiarizer

class MyDiarizer(BaseDiarizer):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def diarize(self, file) -> list[tuple[float, float, str]]:
        # file: path to the audio file
        # return [(start_sec, end_sec, speaker_tag), ...]
        return my_diarize(file, threshold=self.threshold)

    # Optional: lets pipeline.stream() start transcribing before diarization finishes.
    # audio: 16 kHz mono float32 numpy array; yield segments as soon as they are final.
    def iter_segments(self, audio):
        yield from my_incremental_diarize(audio)
```

### Custom Speaker Recognizer

```python
from speechlib import BaseRecognizer

class MyRecognizer(BaseRecognizer):
    # Optional: load models / pre-compute reference voices before the pipeline starts.
    def prepare(self, voices_folder) -> None:
        self.references = embed_all(voices_folder)

    def recognize(self, file_name, voices_folder, segments, identified) -> str:
        # file_name: path to the preprocessed mono WAV
        # voices_folder: root dir with one subfolder per known speaker
        # segments: [[start, end, tag], ...] for this speaker tag
        # identified: names already assigned to other tags (must not reuse)
        # return matched speaker name or "unknown"
        return my_verify(file_name, voices_folder, segments, identified)
```

---

## Examples

### Minimal

```python
from speechlib import Pipeline, PyAnnoteDiarizer, FasterWhisperASR

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(access_token="hf_...", min_speakers=1, max_speakers=2),
    asr_model=FasterWhisperASR("turbo"),
    language=None,
    log_folder="logs",
    output_format="both",
)
segments = pipeline.run("interview.wav")
```

### With Speaker Recognition + SRT

```python
from speechlib import Pipeline, PyAnnoteDiarizer, SpeechBrainRecognizer, FasterWhisperASR

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(access_token="hf_...", min_speakers=1, max_speakers=2),
    speaker_recognition_model=SpeechBrainRecognizer("speechbrain/spkrec-ecapa-voxceleb"),
    asr_model=FasterWhisperASR("turbo", quantization=True, beam_size=5),
    language="en",
    voices_folder="voices",
    log_folder="logs",
    output_format="json",
    srt=True,
    verbose=True,
)
segments = pipeline.run("interview.wav")
```

### Batch Processing

```python
batch_results = pipeline.run(["call1.wav", "call2.wav", "call3.wav"])
# returns list[list[dict]] — one inner list per file, in input order
```

### HuggingFace Backend

```python
from speechlib import Pipeline, PyAnnoteDiarizer, HuggingFaceASR

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(access_token="hf_...", num_speakers=2),
    asr_model=HuggingFaceASR("distil-whisper/distil-small.en"),
    language="en",
    log_folder="logs",
    output_format="json",
)
pipeline.run("interview.wav")
```

### AssemblyAI Backend

```python
from speechlib import Pipeline, PyAnnoteDiarizer, AssemblyAIASR

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(access_token="hf_...", min_speakers=1, max_speakers=2),
    asr_model=AssemblyAIASR(api_key="your_assemblyai_key"),
    log_folder="logs",
    output_format="json",
)
pipeline.run("interview.wav")
```

### Custom ASR Backend

```python
from speechlib import Pipeline, PyAnnoteDiarizer, BaseASR

import nemo.collections.asr as nemo_asr
import threading

class NemoASR(BaseASR):
    def __init__(self):
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_name="nvidia/parakeet-tdt-0.6b-v2"
        )
        self.model.freeze()
        self._lock = threading.Lock()   # this model does not support parallelism unfortunately

    def transcribe(self, audio, language):
        with self._lock:
            if not isinstance(audio, str):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio.read())
                    tmp_path = tmp.name
                try:
                    output = self.model.transcribe([tmp_path], timestamps=False)
                finally:
                    os.remove(tmp_path)
            else:
                output = self.model.transcribe([audio], timestamps=False)

        return output[0].text

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(
        access_token=HF_TOKEN,
        num_speakers=2
    ),
    asr_model=NemoASR(),
    log_folder="logs",
    output_format="json",
)

pipeline.run("interview.wav")
```

---

## Output Format

`pipeline.run()` returns a list of segment dicts (`pipeline.stream()` yields the same dicts one at a time):

```python
[
    {
        "file_name": "interview.wav",
        "start_time": 1.0,
        "end_time": 14.0,
        "text": "Hello, welcome to the show.",
        "speaker": "alice",           # or "SPEAKER_00" if no voices_folder
        "model_used": "turbo",
        "language_detected": "en",
    },
    ...
]
```

Transcript files are saved to `log_folder`:

| Format  | Contents                                             |
| ------- | ---------------------------------------------------- |
| `.txt`  | `speaker (start : end) : text` per line              |
| `.json` | Structured JSON with file metadata and segment array |
| `.srt`  | SRT subtitle file (only when `srt=True`)             |

---

## Audio Preprocessing

Non-WAV files are converted automatically by the pipeline. You can also run preprocessing manually:

```python
from speechlib.convert_to_wav import convert_to_wav
from speechlib.convert_to_mono import convert_to_mono
from speechlib.re_encode import re_encode

file = convert_to_wav("audio.mp3")
convert_to_mono(file)
re_encode(file)
```

---

## Supported Languages

```
af, am, ar, as, az, ba, be, bg, bn, bo, br, bs, ca, cs, cy, da, de, el, en, es, et,
eu, fa, fi, fo, fr, gl, gu, ha, haw, he, hi, hr, ht, hu, hy, id, is, it, ja, jw, ka,
kk, km, kn, ko, la, lb, ln, lo, lt, lv, mg, mi, mk, ml, mn, mr, ms, mt, my, ne, nl,
nn, no, oc, pa, pl, ps, pt, ro, ru, sa, sd, si, sk, sl, sn, so, sq, sr, su, sv, sw,
ta, te, tg, th, tk, tl, tr, tt, uk, ur, uz, vi, yi, yo, zh, yue
```

Sinhala (`si`) uses a dedicated fine-tuned Whisper model and needs `speechlib[sinhala]`.

---

## Performance

Measured on a 6.6-minute two-speaker conversation (`examples/obama_zach.wav`) with `FasterWhisperASR("tiny")` and two reference voices. Hardware: a laptop with 16 logical CPU cores and an NVIDIA RTX 4050 Laptop GPU (6 GB).

### Native vs. pyannote + SpeechBrain (CPU)

CPU only (GPU hidden), `language="en"`. Each setup ran once on a short clip first, so the times below exclude model download and loading.

| Setup                                                 | Diarization | Speaker recognition | Transcription | Total     |
| ----------------------------------------------------- | ----------- | ------------------- | ------------- | --------- |
| v2.0.2: `PyAnnoteDiarizer` + `SpeechBrainRecognizer`  | 199.5 s     | 36.0 s              | 55.9 s        | 291 s     |
| v3: `PyAnnoteDiarizer` + `SpeechBrainRecognizer`      | 198.5 s     | 35.5 s              | 23.4 s        | 257 s     |
| v3: `NemotronDiarizer` + `EcapaRecognizer`, `run()`   | 9.6 s       | 2.7 s               | 28.0 s        | **40 s**  |
| v3: `NemotronDiarizer` + `EcapaRecognizer`, `stream()`| runs alongside transcription | | | 34 s, first segment after **2.2 s** |

- The native diarizer is about 20× faster than pyannote, and the native recognizer about 13× faster than SpeechBrain. The whole pipeline is about 7× faster than v2.0.2.
- Both setups named the speakers correctly. Where both diarizers detect speech, they assign the same speaker 93% of the time. There is no ground truth for this file, so that measures agreement, not accuracy.
- The native diarizer splits the audio into 101 shorter segments, against pyannote's 73. That is why its transcription step takes slightly longer.

### Native pipeline: CPU vs. GPU

| Setup                        | First segment | Full transcript |
| ---------------------------- | ------------- | --------------- |
| CPU, `pipeline.run()`        | —             | 40 s            |
| CPU, `pipeline.stream()`     | 2.2 s         | 34 s            |
| GPU, `pipeline.run()`        | —             | 4.6 s           |
| GPU, `pipeline.stream()`     | 1.2 s         | 3.3 s           |

Diarization alone (`NemotronDiarizer`, 200 s of audio): 4.3 s on CPU (fp32) and 0.14 s on GPU (fp16).

Larger Whisper models make transcription the dominant cost; on GPU, batching (`batch_size`) matters most.

---

## Citation

```bibtex
@software{speechlib,
  author       = {NavodPeiris},
  title        = {Speechlib: Speaker Diarization, Recognition, and Transcription in a Single Pipeline},
  year         = {2024},
  publisher    = {GitHub},
  url          = {https://github.com/NavodPeiris/speechlib}
}
```

---

## Sponsorship ❤️

If you find Speechlib useful, please consider supporting its development:

- [GitHub Sponsors](https://github.com/sponsors/NavodPeiris)

Your support helps maintain and improve the library. Thank you!
