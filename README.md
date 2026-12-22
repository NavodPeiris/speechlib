# Recall.ai - Meeting Transcription API

If you’re looking for a transcription API for meetings, consider checking out [Recall.ai](https://www.recall.ai/?utm_source=github&utm_medium=sponsorship&utm_campaign=speechlib), an API that works with Zoom, Google Meet, Microsoft Teams, and more.
Recall.ai diarizes by pulling the speaker data and separate audio streams from the meeting platforms, which means 100% accurate speaker diarization with actual speaker names.

<h1 align="center">Speechlib</h1>

<p align="center">
  <b>Speaker diarization, speaker recognition and transcription in one Python pipeline.</b><br>
  Transcripts with real speaker names and timestamps, streamed as they are ready, on CPU or GPU.
</p>

<p align="center">
  <a href="https://pypi.org/project/speechlib/"><img src="https://img.shields.io/pypi/v/speechlib?style=flat-square" alt="PyPI version"></a>
  <a href="https://pypi.org/project/speechlib/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square" alt="Python 3.10+"></a>
  <a href="https://pepy.tech/project/speechlib"><img src="https://img.shields.io/pepy/dt/speechlib?style=flat-square" alt="Downloads"></a>
  <a href="https://github.com/NavodPeiris/speechlib/blob/main/LICENSE"><img src="https://img.shields.io/github/license/NavodPeiris/speechlib?style=flat-square" alt="License"></a>
  <a href="https://deepwiki.com/NavodPeiris/speechlib"><img src="https://deepwiki.com/badge.svg" alt="Ask DeepWiki"></a>
</p>

<p align="center">
  <img src="https://github.com/NavodPeiris/speechlib/blob/main/transcript.png?raw=true" width="700" alt="A Speechlib transcript with speaker names and timestamps"/>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#asr-backends">Backends</a> ·
  <a href="#speaker-recognition">Speaker Recognition</a> ·
  <a href="#live-diarization">Live Diarization</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#faq">FAQ</a>
</p>

- **Real speaker names.** Match each voice against short reference recordings, instead of getting `SPEAKER_00`, `SPEAKER_01`.
- **Streaming transcripts.** The first segment arrives in about 2 seconds while the rest of the file is still being processed.
- **No PyTorch required.** The native diarizer (NVIDIA Nemotron 3) and speaker recognizer (ECAPA) run on ONNX Runtime.
- **7× faster than v2.** A 6.6-minute conversation takes 40 s on a laptop CPU instead of 291 s, and 3.3 s on a laptop GPU.
- **Pluggable.** Use faster-whisper, OpenAI Whisper, Hugging Face, AssemblyAI, pyannote or SpeechBrain, or bring your own models.
- **Ready-to-use output.** `.txt`, `.json` and `.srt` files, in any language Whisper supports.

[![Try Speechlib v3: Diarization & Transcription on Socialistic](https://socialistic.ai/api/embed/speechlib-2b651e?lang=en)](https://socialistic.ai/en/skill/speechlib-2b651e?utm_source=github&utm_medium=readme&utm_campaign=20261209-audio-transcription&utm_content=badge)

[Try Speechlib v3 online](https://socialistic.ai/en/skill/speechlib-2b651e?utm_source=github&utm_medium=readme&utm_campaign=20261209-audio-transcription&utm_content=hyperlink) with an interview recording to get speaker-labelled transcripts with timestamps in `.txt`, `.json`, or `.srt` format.

> [!NOTE]
> **Desktop app coming soon.** A Speechlib desktop app is in development, for creating transcripts with speaker names without writing any code. Watch this repository's [releases](https://github.com/NavodPeiris/speechlib/releases) to hear when it's available.

---

## Quick Start

```bash
pip install speechlib
```

> [!TIP]
> **Recommended: the native backend with `pipeline.stream()`.** It is the fastest way to get a transcript: the first segment arrives within seconds, while the rest of the file is still being processed. It runs without PyTorch and needs no Hugging Face token.

```python
from speechlib import Pipeline, FasterWhisperASR
from speechlib.native import NemotronDiarizer, EcapaRecognizer

pipeline = Pipeline(
    diarization_model=NemotronDiarizer(),              # up to 8 speakers
    speaker_recognition_model=EcapaRecognizer(),       # optional: real names instead of SPEAKER_XX
    asr_model=FasterWhisperASR("turbo"),
    voices_folder="voices",                            # optional, see Speaker Recognition
    log_folder="logs",
)

# Each segment is yielded as soon as it is ready.
for seg in pipeline.stream("interview.wav"):
    print(f"[{seg['start_time']:.2f}-{seg['end_time']:.2f}] {seg['speaker']}: {seg['text']}")
# Transcript files are written to log_folder when the loop finishes.
```

On an NVIDIA GPU, install `speechlib[native-gpu]` (see [Installation](#native-backend-onnx-runtime)). The code stays the same.

### Why stream mode is fast

<p align="center">
  <img src="docs/stream-pipeline.png" alt="stream() pipeline: NemotronDiarizer runs in a background thread and sends each final segment to a queue; FasterWhisperASR transcribes the segments with parallel workers on CPU or in batches on GPU; EcapaRecognizer names each speaker once; segments are yielded in order with speaker names" width="900"/>
</p>

<!-- Diagram source: docs/stream-pipeline.mmd. Re-render docs/stream-pipeline.png after editing it. -->

With `run()`, each stage waits for the previous one to finish the whole file: diarize everything, then name speakers, then transcribe. `stream()` overlaps the stages:

1. **Diarization and transcription run at the same time.** `NemotronDiarizer` is a streaming model. It emits each segment as soon as it is final (after the first ~30 s of audio), while it keeps diarizing the rest in a background thread. Transcription starts right away instead of waiting for the whole file.
2. **Every stage is fast on its own.** The diarizer and recognizer run on ONNX Runtime without PyTorch: 9.6 s and 2.7 s on CPU for a 6.6-minute file, against 199.5 s and 36.0 s for pyannote and SpeechBrain.
3. **Transcription keeps the hardware busy.** On CPU, segments are transcribed by several parallel workers. On a GPU, they are grouped into batches as they arrive.
4. **Work is done once, not per segment.** The audio is decoded once and kept in memory (no temporary WAV files). The language is detected once. Reference voices are embedded once in `prepare()`, and each speaker is matched once on up to 60 s of their speech instead of every segment being compared with every reference file.

| 6.6-minute file, Whisper tiny          | First segment | Full transcript |
| -------------------------------------- | ------------- | --------------- |
| v2.0.2 pyannote + SpeechBrain, `run()` | 291 s         | 291 s           |
| Native, `run()` (CPU)                  | 40 s          | 40 s            |
| **Native, `stream()` (CPU)**           | **2.2 s**     | **34 s**        |
| **Native, `stream()` (GPU)**           | **1.2 s**     | **3.3 s**       |

### Other ways to run

**Whole file at once.** `pipeline.run()` returns every segment when the whole file is done. It takes a little longer in total, and nothing comes back until the end.

```python
segments = pipeline.run("interview.wav")
```

**pyannote + SpeechBrain backend.** Requires `pip install "speechlib[pyannote]"` and a Hugging Face token with access to the pyannote models.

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

---

<details open>
<summary><h2 id="requirements" style="display: inline-block">Requirements</h2></summary>

- Python 3.10 or greater
- [ffmpeg](https://ffmpeg.org/download.html), to convert non-WAV files in `pipeline.run()`

> [!WARNING]
> **Windows:** if you see `OSError: [WinError 1314] A required privilege is not held by the client`, see the [FAQ](#faq).

</details>

<br>

<details open>
<summary><h2 id="installation" style="display: inline-block">Installation</h2></summary>

`pip install speechlib` installs the pipeline, `FasterWhisperASR`, and the native ONNX diarizer and recognizer. It does not install PyTorch. Every other backend is an extra:

| Extra                    | Adds                                                                  | Pulls in                          |
| ------------------------ | --------------------------------------------------------------------- | --------------------------------- |
| _(none)_                 | `Pipeline`, `FasterWhisperASR`, `NemotronDiarizer`, `EcapaRecognizer` | faster-whisper, onnxruntime       |
| `speechlib[pyannote]`    | `PyAnnoteDiarizer`                                                    | pyannote.audio, torch             |
| `speechlib[speechbrain]` | `SpeechBrainRecognizer`                                               | speechbrain, torch                |
| `speechlib[whisper]`     | `WhisperASR`, `CustomWhisperASR`                                      | openai-whisper, torch             |
| `speechlib[huggingface]` | `HuggingFaceASR`                                                      | transformers, accelerate, torch   |
| `speechlib[assemblyai]`  | `AssemblyAIASR`                                                       | assemblyai                        |
| `speechlib[sinhala]`     | Sinhala (`language="si"`) with any Whisper backend                    | transformers, torch               |
| `speechlib[native-gpu]`  | GPU for `NemotronDiarizer` and `EcapaRecognizer`                      | onnxruntime-gpu, CUDA 12, cuDNN 9 |
| `speechlib[all]`         | Everything except `native-gpu`                                        |                                   |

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

Using a backend whose extra is missing raises an error that names the extra to install. Exact version pins are in [pyproject.toml](https://github.com/NavodPeiris/speechlib/blob/main/pyproject.toml).

> [!IMPORTANT]
> **Upgrading from 2.x:** `pip install speechlib` no longer installs torch, pyannote, SpeechBrain, openai-whisper, transformers or AssemblyAI. Install `speechlib[all]`, or only the extras you use. The Python API has not changed.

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

> [!WARNING]
> `onnxruntime` and `onnxruntime-gpu` install the same module, and whichever was installed last wins. When the CPU build is hiding the GPU build, speechlib prints a `RuntimeWarning` with the fix above. To switch from GPU back to CPU, uninstall both and install `onnxruntime`.

Models are downloaded from the Hugging Face Hub on first use and cached:

| Component          | Model                                                                                                               | Size                          |
| ------------------ | ------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| `NemotronDiarizer` | [onnx-community/Nemotron-3-Diarization-ONNX](https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX)     | ~200 MB (GPU) / ~400 MB (CPU) |
| `EcapaRecognizer`  | [vedk00/ecapa-voxceleb-speaker-embedding-onnx](https://huggingface.co/vedk00/ecapa-voxceleb-speaker-embedding-onnx) | ~80 MB                        |

</details>

<br>

<details>
<summary><h2 id="gpu-execution" style="display: inline-block">GPU Execution</h2></summary>

Each part of the pipeline picks the GPU on its own when one is available:

| Component                                                                   | Uses the GPU when                                                                                 |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `FasterWhisperASR`                                                          | CTranslate2 finds a CUDA device (CUDA 12 + cuDNN 9). Works even with a CPU-only PyTorch build.    |
| `NemotronDiarizer`, `EcapaRecognizer`                                       | `speechlib[native-gpu]` is installed. The diarizer then switches to its fp16 model automatically. |
| `PyAnnoteDiarizer`, `SpeechBrainRecognizer`, `WhisperASR`, `HuggingFaceASR` | PyTorch is installed with CUDA (see the `--extra-index-url` install above).                       |

On a GPU, `FasterWhisperASR` also transcribes segments in batches (16 at a time by default), which is several times faster than one segment at a time. See [Performance](#performance).

</details>

<br>

<details>
<summary><h2 id="pipeline-parameters" style="display: inline-block">Pipeline Parameters</h2></summary>

| Parameter                   | Type                     | Default  | Description                                                                                          |
| --------------------------- | ------------------------ | -------- | ---------------------------------------------------------------------------------------------------- |
| `diarization_model`         | `BaseDiarizer`           | required | Diarization backend instance                                                                         |
| `asr_model`                 | `BaseASR`                | required | ASR backend instance                                                                                 |
| `speaker_recognition_model` | `BaseRecognizer \| None` | `None`   | Speaker recognition backend; omit to use anonymous `SPEAKER_XX` tags                                 |
| `language`                  | `str \| None`            | `None`   | BCP-47 language code (e.g. `"en"`, `"fr"`), or `None` for auto-detection                             |
| `voices_folder`             | `str \| None`            | `None`   | Root directory of per-speaker reference recordings (see [Speaker Recognition](#speaker-recognition)) |
| `log_folder`                | `str`                    | `"logs"` | Output directory for transcript files                                                                |
| `output_format`             | `str`                    | `"both"` | `"txt"`, `"json"`, or `"both"`                                                                       |
| `verbose`                   | `bool`                   | `False`  | Print per-segment progress and stage timings                                                         |
| `srt`                       | `bool`                   | `False`  | Also write an SRT subtitle file                                                                      |
| `workers`                   | `int \| None`            | `None`   | Threads for parallel transcription. `None` = `cpu_count - 1`, `1` = sequential                       |

</details>

<br>

<details>
<summary><h2 id="streaming-transcripts-pipelinestream" style="display: inline-block">Streaming Transcripts: <code>pipeline.stream()</code></h2></summary>

> [!TIP]
> Recommended for the fastest results with the native backend. See [Quick Start](#quick-start) and [why stream mode is fast](#why-stream-mode-is-fast).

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

</details>

<br>

<details>
<summary><h2 id="asr-backends" style="display: inline-block">ASR Backends</h2></summary>

| Backend            | Install                  | Runs  | GPU                | Best for                                           |
| ------------------ | ------------------------ | ----- | ------------------ | -------------------------------------------------- |
| `FasterWhisperASR` | core                     | local | CTranslate2 (CUDA) | **Default.** Fastest local Whisper, batched on GPU |
| `WhisperASR`       | `speechlib[whisper]`     | local | PyTorch (CUDA)     | The reference OpenAI Whisper implementation        |
| `CustomWhisperASR` | `speechlib[whisper]`     | local | PyTorch (CUDA)     | Your own fine-tuned Whisper checkpoint             |
| `HuggingFaceASR`   | `speechlib[huggingface]` | local | PyTorch (CUDA)     | Any Hugging Face ASR model, e.g. distil-whisper    |
| `AssemblyAIASR`    | `speechlib[assemblyai]`  | cloud | —                  | No local compute; needs an AssemblyAI API key      |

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

Any Hugging Face `automatic-speech-recognition` model. Requires `speechlib[huggingface]`.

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

</details>

<br>

<details>
<summary><h2 id="diarization" style="display: inline-block">Diarization</h2></summary>

|                      | `NemotronDiarizer` _(native, recommended)_ | `PyAnnoteDiarizer`           |
| -------------------- | ------------------------------------------ | ---------------------------- |
| Install              | core                                       | `speechlib[pyannote]`        |
| Hugging Face token   | not needed                                 | required                     |
| Speaker count        | up to 8, found automatically               | min / max, or an exact count |
| Overlapping speech   | yes                                        | yes                          |
| Streaming            | yes (`stream()`, `iter_segments()`)        | no                           |
| 6.6-minute file, CPU | 9.6 s                                      | 199.5 s                      |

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

> [!NOTE]
> The Nemotron 3 Diarization weights are licensed under the [OpenMDW License 1.1](https://openmdw.ai/license/1-1/) (commercial use allowed).

### PyAnnoteDiarizer

Requires `speechlib[pyannote]` and a Hugging Face token with access to `pyannote/speaker-diarization@2.1` and `pyannote/segmentation`.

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

</details>

<br>

<details>
<summary><h2 id="live-diarization" style="display: inline-block">Live Diarization</h2></summary>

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

| Mode                | Input latency | Use for                                             |
| ------------------- | ------------- | --------------------------------------------------- |
| `ultra_low_latency` | 0.32 s        | live audio                                          |
| `very_low_latency`  | 0.64 s        | live audio                                          |
| `low_latency`       | 1.04 s        | live audio (default)                                |
| `offline`           | 30.4 s        | recorded audio: most accurate and ~15x less compute |

Segment times are seconds from the start of the stream. `load_audio(path)` loads any file as 16 kHz mono float32, which is handy for simulating a stream from a file. Lower-latency modes need more compute; on CPU, `low_latency` runs about 2x faster than real time, and on a GPU about 40x.

</details>

<br>

<details>
<summary><h2 id="speaker-recognition" style="display: inline-block">Speaker Recognition</h2></summary>

Provide a `voices_folder` with one subfolder per known speaker containing reference recordings. The recognizer maps diarization tags to real names. Without a `voices_folder`, speakers are labelled `SPEAKER_00`, `SPEAKER_01`, and so on.

```
voices_folder/
├── alice/
│   └── alice_sample.wav
└── bob/
    └── bob_sample.wav
```

|                      | `EcapaRecognizer` _(native, recommended)_ | `SpeechBrainRecognizer`               |
| -------------------- | ----------------------------------------- | ------------------------------------- |
| Install              | core                                      | `speechlib[speechbrain]`              |
| Model                | ECAPA-VoxCeleb on ONNX Runtime            | ECAPA-VoxCeleb on PyTorch             |
| Matching             | once per speaker, references cached       | every segment against every reference |
| 6.6-minute file, CPU | 2.7 s                                     | 36.0 s                                |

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

Reference recordings can be `.wav`, `.flac`, `.ogg` or `.mp3`.

### SpeechBrainRecognizer

Requires `speechlib[speechbrain]`.

```python
from speechlib import Pipeline, PyAnnoteDiarizer, SpeechBrainRecognizer, FasterWhisperASR

pipeline = Pipeline(
    diarization_model=PyAnnoteDiarizer(access_token="hf_..."),
    speaker_recognition_model=SpeechBrainRecognizer("speechbrain/spkrec-ecapa-voxceleb"),
    asr_model=FasterWhisperASR("turbo"),
    voices_folder="voices",
)
```

</details>

<br>

<details>
<summary><h2 id="customizing-the-pipeline" style="display: inline-block">Customizing the Pipeline</h2></summary>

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

</details>

<br>

<details>
<summary><h2 id="examples" style="display: inline-block">Examples</h2></summary>

### Speaker names + SRT subtitles

```python
from speechlib import Pipeline, FasterWhisperASR
from speechlib.native import NemotronDiarizer, EcapaRecognizer

pipeline = Pipeline(
    diarization_model=NemotronDiarizer(),
    speaker_recognition_model=EcapaRecognizer(),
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

### Batch processing

```python
batch_results = pipeline.run(["call1.wav", "call2.wav", "call3.wav"])
# returns list[list[dict]] — one inner list per file, in input order
```

### Custom ASR backend: NVIDIA Parakeet (NeMo)

```python
import os
import tempfile
import threading

import nemo.collections.asr as nemo_asr
from speechlib import Pipeline, BaseASR
from speechlib.native import NemotronDiarizer

class NemoASR(BaseASR):
    def __init__(self):
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_name="nvidia/parakeet-tdt-0.6b-v2"
        )
        self.model.freeze()
        self._lock = threading.Lock()   # this model is not safe to call from several threads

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
    diarization_model=NemotronDiarizer(),
    asr_model=NemoASR(),
    log_folder="logs",
    output_format="json",
)

pipeline.run("interview.wav")
```

</details>

<br>

<details>
<summary><h2 id="output-format" style="display: inline-block">Output Format</h2></summary>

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

</details>

<br>

<details>
<summary><h2 id="audio-preprocessing" style="display: inline-block">Audio Preprocessing</h2></summary>

Non-WAV files are converted automatically by the pipeline. You can also run preprocessing manually:

```python
from speechlib.convert_to_wav import convert_to_wav
from speechlib.convert_to_mono import convert_to_mono
from speechlib.re_encode import re_encode

file = convert_to_wav("audio.mp3")
convert_to_mono(file)
re_encode(file)
```

</details>

<br>

<details>
<summary><h2 id="supported-languages" style="display: inline-block">Supported Languages</h2></summary>

```
af, am, ar, as, az, ba, be, bg, bn, bo, br, bs, ca, cs, cy, da, de, el, en, es, et,
eu, fa, fi, fo, fr, gl, gu, ha, haw, he, hi, hr, ht, hu, hy, id, is, it, ja, jw, ka,
kk, km, kn, ko, la, lb, ln, lo, lt, lv, mg, mi, mk, ml, mn, mr, ms, mt, my, ne, nl,
nn, no, oc, pa, pl, ps, pt, ro, ru, sa, sd, si, sk, sl, sn, so, sq, sr, su, sv, sw,
ta, te, tg, th, tk, tl, tr, tt, uk, ur, uz, vi, yi, yo, zh, yue
```

Sinhala (`si`) uses a dedicated fine-tuned Whisper model and needs `speechlib[sinhala]`.

</details>

<br>

<details>
<summary><h2 id="performance" style="display: inline-block">Performance</h2></summary>

Measured on a 6.6-minute two-speaker conversation (`examples/obama_zach.wav`) with `FasterWhisperASR("tiny")` and two reference voices. Hardware: a laptop with 16 logical CPU cores and an NVIDIA RTX 4050 Laptop GPU (6 GB).

### Native vs. pyannote + SpeechBrain (CPU)

CPU only (GPU hidden), `language="en"`. Each setup ran once on a short clip first, so the times below exclude model download and loading.

| Setup                                                  | Diarization                  | Speaker recognition | Transcription | Total                               |
| ------------------------------------------------------ | ---------------------------- | ------------------- | ------------- | ----------------------------------- |
| v2.0.2: `PyAnnoteDiarizer` + `SpeechBrainRecognizer`   | 199.5 s                      | 36.0 s              | 55.9 s        | 291 s                               |
| v3: `PyAnnoteDiarizer` + `SpeechBrainRecognizer`       | 198.5 s                      | 35.5 s              | 23.4 s        | 257 s                               |
| v3: `NemotronDiarizer` + `EcapaRecognizer`, `run()`    | 9.6 s                        | 2.7 s               | 28.0 s        | **40 s**                            |
| v3: `NemotronDiarizer` + `EcapaRecognizer`, `stream()` | runs alongside transcription |                     |               | 34 s, first segment after **2.2 s** |

- Both setups named the speakers correctly. Where both diarizers detect speech, they assign the same speaker 93% of the time. There is no ground truth for this file, so that measures agreement, not accuracy.
- The native diarizer splits the audio into 101 shorter segments, against pyannote's 73. That is why its transcription step takes slightly longer.

### Native pipeline: CPU vs. GPU

| Setup                    | First segment | Full transcript |
| ------------------------ | ------------- | --------------- |
| CPU, `pipeline.run()`    | —             | 40 s            |
| CPU, `pipeline.stream()` | 2.2 s         | 34 s            |
| GPU, `pipeline.run()`    | —             | 4.6 s           |
| GPU, `pipeline.stream()` | 1.2 s         | 3.3 s           |

Diarization alone (`NemotronDiarizer`, 200 s of audio): 4.3 s on CPU (fp32) and 0.14 s on GPU (fp16). With larger Whisper models, transcription becomes the main cost; on a GPU, batching (`batch_size`) matters most.

</details>

<br>

<details>
<summary><h2 id="faq" style="display: inline-block">FAQ & Troubleshooting</h2></summary>

**`ModuleNotFoundError: ... needs the optional dependency ...`**<br>
That backend lives in an extra. Install the one named in the message, for example `pip install "speechlib[pyannote]"`, or `pip install "speechlib[all]"` for everything.

**The native backend doesn't use my GPU.**<br>
faster-whisper installs the CPU-only `onnxruntime`, which hides `onnxruntime-gpu`. Run `pip uninstall -y onnxruntime onnxruntime-gpu`, then `pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"`. speechlib prints a `RuntimeWarning` when it detects this.

**Errors converting `.mp3` or `.m4a` files, such as `Couldn't find ffmpeg`.**<br>
`pipeline.run()` converts non-WAV files with ffmpeg. Install it (`winget install ffmpeg`, `brew install ffmpeg`, or `sudo apt install ffmpeg`) and make sure it is on your `PATH`.

**Windows: `OSError: [WinError 1314] A required privilege is not held by the client`.**<br>
SpeechBrain and pyannote create symbolic links when they fetch models, which Windows allows only for administrators or with Developer Mode on. Turn on Developer Mode (Settings → System → For developers), or run your terminal or IDE as administrator.

**`hf_hub_download() got an unexpected keyword argument 'use_auth_token'` with `PyAnnoteDiarizer`.**<br>
pyannote 3.4 needs an older Hugging Face Hub client. Run `pip install --force-reinstall huggingface-hub==0.36.0`.

**Out of GPU memory.**<br>
Lower `FasterWhisperASR(batch_size=...)`, use `quantization=True`, or pick a smaller Whisper model.

</details>

---

## Contributing

Bug reports, ideas and pull requests are welcome. Open an [issue](https://github.com/NavodPeiris/speechlib/issues) or a [pull request](https://github.com/NavodPeiris/speechlib/pulls) on GitHub.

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

## Sponsorship ❤️

If you find Speechlib useful, please consider supporting its development:

- [GitHub Sponsors](https://github.com/sponsors/NavodPeiris)

Your support helps maintain and improve the library. Thank you!
