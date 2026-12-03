# Custom Wake-Word Models (`models/wake/`)

All trained [openWakeWord](https://github.com/dscripka/openWakeWord) `.onnx` classifier files live directly in this directory under descriptive filenames (no model is named `pudgy.onnx`). Every model and its supported wake words are registered in `models.json`.

- **Active selection precedence:** `--wake-model <name>` CLI flag > `PUDGY_WAKE_ACTIVE` env var > `pudgy.toml` `wake_active` > `active` in `models.json` (pass `"all"` to run every registered `.onnx` classifier concurrently).
- **Dashboard & diagnostics:** `make dev` / `make dev-mock` displays the active model name, sensitivity threshold, and registered wake words; `make doctor` verifies the active file and prints all registered wake words.
- **Shared extractors:** `features/` holds the Apache-2.0 licensed openWakeWord `v0.5.1` preprocessing models (`melspectrogram.onnx` and `embedding_model.onnx`) used at runtime via `onnxruntime` + `numpy` with zero extra `pip install` steps.
