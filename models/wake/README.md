# Custom Wake-Word Models (`models/wake/`)

Drop trained [openWakeWord](https://github.com/dscripka/openWakeWord) `.onnx` classifier files directly in this folder (for example `pudgy.onnx`) and commit them to Git. Pudgy auto-loads only top-level `models/wake/*.onnx` files with zero extra `pip install` or download steps — subdirectories (`features/`, `onnx_models/`) are not treated as active wake classifiers.

The `features/` subdirectory contains the shared Apache-2.0 licensed openWakeWord `v0.5.1` preprocessing models (`melspectrogram.onnx` and `embedding_model.onnx`) required to turn raw 16 kHz microphone audio into speech embeddings before running each custom wake classifier.

The `onnx_models/` subdirectory stores all trained wake `.onnx` variants under descriptive names (never `pudgy.onnx`), along with `onnx_models/models.txt` documenting each model's wake words. To switch active models, move the current `models/wake/pudgy.onnx` back into `onnx_models/` under its descriptive name, then move the desired `.onnx` file out to `models/wake/pudgy.onnx`.
