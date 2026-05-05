# simpleGLaDOS
conversation with GLaDOS

Raspberry Pi voice pipeline:

- Listen to the microphone continuously.
- If input loudness crosses a threshold, run the local TFLite keyword model.
- If the keyword probability is at least `0.8`, switch into `record-armed` mode.
- In `record-armed`, start a real recording when speech becomes loud enough.
- Stop recording after about 1 second of silence.
- Transcribe the WAV file with `whisper.cpp`.
- Send the transcript to `llama.cpp` server.
- Stream the reply to `piper` and play it through `aplay`.
- If the keyword is heard again while TTS is playing, stop playback immediately and return to `record-armed`.

## Files

- `glados_assistant.py`: end-to-end microphone -> keyword -> recording -> whisper -> llama -> piper pipeline
- `keyword_model/ver1(marvin)/kws2_float32.tflite`: keyword detector model
- `keyword_model/ver1(marvin)/kws2.py`: training/export reference used for feature extraction

## Raspberry Pi setup

Install system packages:

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv portaudio19-dev libsndfile1 ffmpeg alsa-utils
```

Install Python packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install tflite-runtime
```

Prepare local binaries:

- Build `whisper.cpp` and keep `whisper-cli` at `whisper.cpp/build/bin/whisper-cli`, or pass `--whisper-cli`.
- Run `llama.cpp` server separately and expose an OpenAI-compatible endpoint such as `http://127.0.0.1:8080/v1/chat/completions`.
- Make sure `piper` is available on `PATH`, or pass `--piper-cli`.

## Run

```bash
python3 glados_assistant.py \
  --whisper-model whisper.cpp/models/ggml-base.bin \
  --piper-model piper/ko_KR-example-medium.onnx \
  --llama-url http://127.0.0.1:8080 \
  --llama-model local-model
```

Useful tuning options:

- `--keyword-threshold 0.8`
- `--keyword-trigger-rms 0.02`
- `--record-trigger-rms 0.025`
- `--silence-rms 0.012`
- `--silence-seconds 1.0`
- `--armed-timeout-seconds 8.0`
- `--language ko`
- `--input-sample-rate 48000`
- `--input-device 0`
- `--list-devices`

Start with the defaults, then tune RMS thresholds to match your microphone gain and room noise.
If your microphone does not support `16000Hz` capture directly, leave `--input-sample-rate` unset and the script will use the input device's default sample rate and resample internally to `16000Hz`.
Use `python3 glados_assistant.py --list-devices` to see sounddevice input device numbers, then pass one with `--input-device`.
