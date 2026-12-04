# Smart Turn v3.2 ONNX (`models/turn/`)

Local audio-native end-of-turn (prosody & intonation) classifier used by `pudgy/turn.py` and `pudgy/capture.py`.

- **File:** `smart-turn-v3.2-cpu.onnx` (INT8 quantized CPU model, ~8.7 MB)
- **Source:** [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) (`pipecat-ai/smart-turn` repository)
- **License:** BSD-2-Clause
- **Role:** Given up to 8 seconds of 16 kHz audio (`(1, 80, 800)` Whisper log-mel features), outputs a `0..1` probability that the speaker has finished their turn rather than pausing mid-thought.
