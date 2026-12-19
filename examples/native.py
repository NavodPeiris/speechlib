"""
Native (ONNX Runtime) components: no torch / pyannote / speechbrain / NeMo for
diarization and speaker recognition, and no Hugging Face token needed.

    pip install speechlib[native]
"""
import numpy as np
from speechlib import Pipeline, FasterWhisperASR
from speechlib.native import NemotronDiarizer, EcapaRecognizer, load_audio

audio_file_path = "obama_zach_short.wav"

pipeline = Pipeline(
    diarization_model=NemotronDiarizer(),            # up to 8 speakers; precision="int8" for a smaller download
    speaker_recognition_model=EcapaRecognizer(),
    asr_model=FasterWhisperASR("tiny"),
    voices_folder="voices",
    log_folder="logs",
    output_format="both",
)


# ==========================================
# Example 1: drop-in components for the regular pipeline
# ==========================================
print("--- Example 1: native diarization + recognition ---")
segments = pipeline.run(audio_file_path)


'''
# ==========================================
# Example 2: transcript of a file, segment by segment, while it is processed
# ==========================================
print("\n--- Example 2: Pipeline.stream ---")
for seg in pipeline.stream(audio_file_path):     # transcript files are written at the end
    print(f"[{seg['start_time']:7.2f} - {seg['end_time']:7.2f}] {seg['speaker']}: {seg['text']}")
'''

'''
# ==========================================
# Example 3: live diarization (simulated with 100 ms packets from a file)
# ==========================================
print("\n--- Example 3: live diarization ---")
diarizer = NemotronDiarizer()
session = diarizer.stream("low_latency")              # 1.04 s; also very_low_latency, ultra_low_latency
audio: np.ndarray = load_audio(audio_file_path)       # 16 kHz mono float32

packet = 1600
for i in range(0, audio.size, packet):
    for start, end, speaker in session.push(audio[i : i + packet]):
        print(f"[{i / 16000:6.1f}s] {speaker}: {start:.2f} - {end:.2f}")
for start, end, speaker in session.flush():
    print(f"[  end ] {speaker}: {start:.2f} - {end:.2f}")
'''