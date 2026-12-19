for building package:

- uv build

for publishing:

- uv publish --token "pypi token"

for install locally for testing:

cd examples
python -m venv venv
venv/scripts/activate

core (native ONNX diarizer + recognizer, FasterWhisperASR, no torch):

- pip install ../dist/speechlib-3.0.0-py3-none-any.whl

with extras (pyannote, speechbrain, whisper, huggingface, assemblyai, sinhala, native, all):

- pip install "../dist/speechlib-3.0.0-py3-none-any.whl[all]"
- pip install "../dist/speechlib-3.0.0-py3-none-any.whl[pyannote,speechbrain]"

torch-based extras on gpu:

- pip install "../dist/speechlib-3.0.0-py3-none-any.whl[all]" --extra-index-url https://download.pytorch.org/whl/cu126

native backend on gpu (faster-whisper's cpu onnxruntime hides the gpu build, so replace it):

- pip install "../dist/speechlib-3.0.0-py3-none-any.whl[native-gpu]"
- pip uninstall -y onnxruntime onnxruntime-gpu
- pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"
- python -c "import onnxruntime as o; print(o.get_available_providers())"   (should list CUDAExecutionProvider)

after code changes, rebuild and reinstall over the old wheel (same version number):

- uv build
- pip install --force-reinstall --no-deps ../dist/speechlib-3.0.0-py3-none-any.whl

or skip wheels and install the source in editable mode, so code changes apply without reinstalling:

- pip install -e "..[all]"
