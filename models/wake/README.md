# Custom Wake-Word Models (`models/wake/`)

Drop trained [openWakeWord](https://github.com/dscripka/openWakeWord) `.onnx` classifier files directly in this folder (for example `hey_pudgy.onnx`, `okay_pudgy.onnx`) and commit them to Git. Pudgy loads them automatically with zero extra `pip install` or download steps.

The `features/` subdirectory contains the shared Apache-2.0 licensed openWakeWord `v0.5.1` preprocessing models (`melspectrogram.onnx` and `embedding_model.onnx`) required to turn raw 16 kHz microphone audio into speech embeddings before running each custom wake classifier.
