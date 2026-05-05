#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import requests
import sounddevice as sd

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    input_sample_rate: int = 16000
    input_device: str | int | None = None
    keyword_window_samples: int = 16000
    block_duration: float = 0.1
    keyword_trigger_rms: float = 0.02
    record_trigger_rms: float = 0.025
    silence_rms: float = 0.012
    silence_seconds: float = 1.0
    record_preroll_seconds: float = 0.5
    armed_timeout_seconds: float = 8.0
    keyword_cooldown_seconds: float = 1.2

    @property
    def block_size(self) -> int:
        return int(self.sample_rate * self.block_duration)

    @property
    def input_block_size(self) -> int:
        return int(self.input_sample_rate * self.block_duration)


@dataclass
class KeywordConfig:
    model_path: Path
    threshold: float = 0.8
    n_mels: int = 64
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400
    fmin: int = 20
    positive_class_index: int = 1


@dataclass
class WhisperConfig:
    cli_path: Path
    model_path: Path
    language: str = "en"


@dataclass
class LlamaConfig:
    server_url: str = "http://127.0.0.1:8080"
    model_name: str = "local-model"
    system_prompt: str = (
        "You are GLaDOS. Reply in English with a dry, sharp, slightly sarcastic tone, "
        "but stay helpful and concise."
    )
    temperature: float = 0.7
    max_tokens: int = 512


@dataclass
class PiperConfig:
    cli_path: Path
    model_path: Path
    sample_rate: int = 22050
    aplay_path: str = "aplay"
    aplay_device: str = "hw:3,0"
    output_wav_path: Path = Path("reply.wav")


@dataclass
class AppConfig:
    audio: AudioConfig
    keyword: KeywordConfig
    whisper: WhisperConfig
    llama: LlamaConfig
    piper: PiperConfig
    recordings_dir: Path


class KeywordDetector:
    def __init__(self, config: KeywordConfig, sample_rate: int) -> None:
        self.config = config
        self.sample_rate = sample_rate
        self.interpreter = Interpreter(model_path=str(config.model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        self.input_shape = list(self.input_details["shape"])
        self.input_dtype = self.input_details["dtype"]

        print("[keyword] model input shape:", self.input_shape)
        print("[keyword] model input dtype:", self.input_dtype)
        print("[keyword] model output shape:", self.output_details["shape"])

    def predict(self, audio: np.ndarray) -> tuple[int, float, np.ndarray]:
        input_tensor = self._preprocess_audio(audio)
        self.interpreter.set_tensor(self.input_details["index"], input_tensor)
        self.interpreter.invoke()
        output = np.array(self.interpreter.get_tensor(self.output_details["index"])).reshape(-1)

        if len(output) == 1:
            score = float(output[0])
            pred = int(score >= self.config.threshold)
            return pred, score, output

        pred = int(np.argmax(output))
        positive_index = self.config.positive_class_index
        if positive_index >= len(output):
            positive_index = pred
        score = float(output[positive_index])
        return pred, score, output

    def _extract_log_mel(self, audio_int16: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio_int16, dtype=np.float32).reshape(-1) / 32768.0
        if audio.shape[0] < 16000:
            audio = np.pad(audio, (0, 16000 - audio.shape[0]))
        else:
            audio = audio[:16000]

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            n_mels=self.config.n_mels,
            fmin=self.config.fmin,
            fmax=self.sample_rate // 2,
            power=2.0,
            center=False,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max).T
        mean = log_mel.mean()
        std = log_mel.std() + 1e-6
        return ((log_mel - mean) / std).astype(np.float32)

    def _preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        audio_int16 = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio_int16 * 32767.0).astype(np.int16)
        features = self._extract_log_mel(audio_int16)

        shape = [dimension for dimension in self.input_shape if dimension > 0]
        if len(shape) == 2:
            expected_t, expected_f = shape[0], shape[1]
        elif len(shape) == 3:
            expected_t, expected_f = shape[1], shape[2]
        elif len(shape) == 4:
            expected_t, expected_f = shape[1], shape[2]
        else:
            raise ValueError(f"Unsupported keyword input shape: {self.input_shape}")

        if features.shape[1] > expected_f:
            features = features[:, :expected_f]
        elif features.shape[1] < expected_f:
            pad_f = np.zeros((features.shape[0], expected_f - features.shape[1]), dtype=np.float32)
            features = np.concatenate([features, pad_f], axis=1)

        if features.shape[0] > expected_t:
            features = features[:expected_t, :]
        elif features.shape[0] < expected_t:
            pad_t = np.zeros((expected_t - features.shape[0], expected_f), dtype=np.float32)
            features = np.concatenate([features, pad_t], axis=0)

        if len(self.input_shape) == 2:
            tensor = features
        elif len(self.input_shape) == 3:
            tensor = features[np.newaxis, :, :]
        elif len(self.input_shape) == 4:
            tensor = features[np.newaxis, :, :, np.newaxis]
        else:
            raise ValueError(f"Unsupported keyword input shape: {self.input_shape}")

        return tensor.astype(self.input_dtype)


class PiperStreamer:
    def __init__(self, config: PiperConfig) -> None:
        self.config = config
        self.lock = threading.Lock()
        self.current_session_id: int | None = None
        self.current_piper_proc: subprocess.Popen[bytes] | None = None
        self.current_aplay_proc: subprocess.Popen[bytes] | None = None

    def set_session(self, session_id: int | None) -> None:
        with self.lock:
            self.current_session_id = session_id

    def speak_text(self, text: str, session_id: int) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._speak_text(session_id, cleaned)

    def interrupt(self) -> None:
        with self.lock:
            self.current_session_id = None
            procs = [self.current_piper_proc, self.current_aplay_proc]
            self.current_piper_proc = None
            self.current_aplay_proc = None

        for proc in procs:
            if proc is not None and proc.poll() is None:
                proc.terminate()

    def close(self) -> None:
        self.interrupt()

    def _speak_text(self, session_id: int, text: str) -> None:
        output_wav_path = self.config.output_wav_path
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        piper_cmd = [
            str(self.config.cli_path),
            "--model",
            str(self.config.model_path),
            "--output_file",
            str(output_wav_path),
        ]
        aplay_cmd = [
            self.config.aplay_path,
            "-D",
            self.config.aplay_device,
            str(output_wav_path),
        ]

        piper_proc = subprocess.Popen(
            piper_cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with self.lock:
            self.current_piper_proc = piper_proc
            self.current_aplay_proc = None

        assert piper_proc.stdin is not None
        assert piper_proc.stderr is not None

        piper_proc.stdin.write((text + "\n").encode("utf-8"))
        piper_proc.stdin.close()
        piper_stderr = piper_proc.stderr.read()
        piper_returncode = piper_proc.wait()

        with self.lock:
            interrupted = self.current_session_id != session_id
            if self.current_piper_proc is piper_proc:
                self.current_piper_proc = None

        if interrupted:
            return

        piper_stderr_text = piper_stderr.decode("utf-8", errors="ignore")

        if piper_returncode != 0:
            raise RuntimeError(
                f"piper failed with code {piper_returncode}: "
                f"{piper_stderr_text}"
            )

        aplay_proc = subprocess.Popen(
            aplay_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with self.lock:
            self.current_aplay_proc = aplay_proc

        assert aplay_proc.stderr is not None
        aplay_stderr = aplay_proc.stderr.read()
        aplay_returncode = aplay_proc.wait()

        with self.lock:
            interrupted = self.current_session_id != session_id
            if self.current_aplay_proc is aplay_proc:
                self.current_aplay_proc = None

        if interrupted:
            return

        if aplay_returncode != 0:
            raise RuntimeError(
                f"aplay failed with code {aplay_returncode}: "
                f"{aplay_stderr.decode('utf-8', errors='ignore')}"
            )


class LlamaStreamer:
    def __init__(self, config: LlamaConfig) -> None:
        self.config = config

    def get_reply(self, user_text: str, cancel_event: threading.Event | None = None) -> str:
        url = self.config.server_url.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": self.config.model_name,
            "stream": False,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": user_text},
            ],
        }

        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        if cancel_event is not None and cancel_event.is_set():
            return ""

        packet = response.json()
        choices = packet.get("choices") or []
        if not choices:
            return ""

        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None:
            return ""

        return str(content)


class VoiceAssistant:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.keyword_detector = KeywordDetector(config.keyword, config.audio.sample_rate)
        self.llama = LlamaStreamer(config.llama)
        self.piper = PiperStreamer(config.piper)
        self.audio_history: deque[float] = deque(
            maxlen=config.audio.keyword_window_samples
        )
        self.preroll_blocks: deque[np.ndarray] = deque(
            maxlen=max(1, math.ceil(config.audio.record_preroll_seconds / config.audio.block_duration))
        )
        self.state = "listening"
        self.armed_until = 0.0
        self.keyword_cooldown_until = 0.0
        self.recording_blocks: list[np.ndarray] = []
        self.silence_blocks = 0
        self.recording_index = 0
        self.response_lock = threading.Lock()
        self.response_session_counter = 0
        self.active_response_session_id: int | None = None
        self.active_response_cancel_event: threading.Event | None = None

        self.config.recordings_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        input_block_size = self.config.audio.input_block_size
        print(
            "Voice assistant started. "
            f"input_rate={self.config.audio.input_sample_rate}, "
            f"process_rate={self.config.audio.sample_rate}. "
            "Press Ctrl+C to stop."
        )

        try:
            with sd.InputStream(
                samplerate=self.config.audio.input_sample_rate,
                channels=1,
                dtype="float32",
                device=self.config.audio.input_device,
                blocksize=input_block_size,
            ) as stream:
                while True:
                    block, _overflowed = stream.read(input_block_size)
                    samples = np.squeeze(block, axis=1).astype(np.float32)
                    processed = self._resample_to_processing_rate(samples)
                    self._handle_block(processed)
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.piper.close()

    def _resample_to_processing_rate(self, samples: np.ndarray) -> np.ndarray:
        if self.config.audio.input_sample_rate == self.config.audio.sample_rate:
            return samples
        return librosa.resample(
            samples,
            orig_sr=self.config.audio.input_sample_rate,
            target_sr=self.config.audio.sample_rate,
        ).astype(np.float32)

    def _handle_block(self, samples: np.ndarray) -> None:
        now = time.monotonic()
        rms = float(np.sqrt(np.mean(np.square(samples)) + 1e-12))

        self.audio_history.extend(samples.tolist())
        self.preroll_blocks.append(samples.copy())

        if self.state == "listening":
            self._handle_listening(rms, now)
            return

        if self.state == "armed":
            self._handle_armed(rms, now)
            return

        if self.state == "recording":
            self._handle_recording(samples, rms)
            return

        if self.state == "speaking":
            self._handle_speaking(rms, now)

    def _handle_listening(self, rms: float, now: float) -> None:
        if rms < self.config.audio.keyword_trigger_rms:
            return
        if now < self.keyword_cooldown_until:
            return
        if len(self.audio_history) < self.config.audio.keyword_window_samples:
            return

        audio = np.asarray(self.audio_history, dtype=np.float32)
        pred, score, raw = self.keyword_detector.predict(audio)
        if pred == self.config.keyword.positive_class_index and score >= self.config.keyword.threshold:
            print(
                f"[keyword] rms={rms:.4f} pred={pred} "
                f"marvin_prob={score:.4f} raw={raw.tolist()}"
            )

        if pred == self.config.keyword.positive_class_index and score >= self.config.keyword.threshold:
            self.keyword_cooldown_until = now + self.config.audio.keyword_cooldown_seconds
            self.state = "armed"
            self.armed_until = now + self.config.audio.armed_timeout_seconds
            print("[state] record-armed")

    def _handle_armed(self, rms: float, now: float) -> None:
        if now > self.armed_until:
            self.state = "listening"
            print("[state] listening (armed timeout)")
            return

        if rms >= self.config.audio.record_trigger_rms:
            self.state = "recording"
            self.recording_blocks = [block.copy() for block in self.preroll_blocks]
            self.silence_blocks = 0
            print("[state] recording")

    def _handle_speaking(self, rms: float, now: float) -> None:
        if rms < self.config.audio.keyword_trigger_rms:
            return
        if now < self.keyword_cooldown_until:
            return
        if len(self.audio_history) < self.config.audio.keyword_window_samples:
            return

        audio = np.asarray(self.audio_history, dtype=np.float32)
        pred, score, raw = self.keyword_detector.predict(audio)
        if pred == self.config.keyword.positive_class_index and score >= self.config.keyword.threshold:
            print(
                f"[interrupt-check] rms={rms:.4f} pred={pred} "
                f"marvin_prob={score:.4f} raw={raw.tolist()}"
            )

        if pred == self.config.keyword.positive_class_index and score >= self.config.keyword.threshold:
            self.keyword_cooldown_until = now + self.config.audio.keyword_cooldown_seconds
            print("[interrupt] keyword detected during playback")
            self._interrupt_active_response()
            self.state = "armed"
            self.armed_until = now + self.config.audio.armed_timeout_seconds
            print("[state] record-armed")

    def _handle_recording(self, samples: np.ndarray, rms: float) -> None:
        self.recording_blocks.append(samples.copy())

        if rms < self.config.audio.silence_rms:
            self.silence_blocks += 1
        else:
            self.silence_blocks = 0

        silence_limit = math.ceil(
            self.config.audio.silence_seconds / self.config.audio.block_duration
        )
        if self.silence_blocks >= silence_limit:
            self._finish_recording()

    def _finish_recording(self) -> None:
        audio = np.concatenate(self.recording_blocks, axis=0)
        wav_path = self.config.recordings_dir / f"recording_{self.recording_index:04d}.wav"
        self.recording_index += 1
        self._write_wav(wav_path, audio)
        print(f"[recording] saved {wav_path}")
        self.recording_blocks = []
        self.silence_blocks = 0
        self._start_response_pipeline(wav_path)

    def _transcribe(self, wav_path: Path) -> str:
        txt_prefix = wav_path.with_suffix("")
        cmd = [
            str(self.config.whisper.cli_path),
            "-m",
            str(self.config.whisper.model_path),
            "-f",
            str(wav_path),
            "-l",
            self.config.whisper.language,
            "-nt",
            "-of",
            str(txt_prefix),
            "-otxt",
        ]
        completed = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"whisper.cpp failed with code {completed.returncode}: {completed.stderr}"
            )

        txt_path = txt_prefix.with_suffix(".txt")
        if txt_path.exists():
            return txt_path.read_text(encoding="utf-8").strip()

        return completed.stdout.strip()

    def _answer(
        self,
        transcript: str,
        session_id: int,
        cancel_event: threading.Event,
    ) -> None:
        reply_text = self.llama.get_reply(transcript, cancel_event=cancel_event).strip()
        if cancel_event.is_set():
            return

        print(f"[llama] {reply_text}")
        if reply_text:
            self.piper.speak_text(reply_text, session_id)

    def _start_response_pipeline(self, wav_path: Path) -> None:
        with self.response_lock:
            self.response_session_counter += 1
            session_id = self.response_session_counter
            cancel_event = threading.Event()
            self.active_response_session_id = session_id
            self.active_response_cancel_event = cancel_event

        self.piper.set_session(session_id)
        self.state = "speaking"
        print("[state] speaking")

        thread = threading.Thread(
            target=self._run_response_pipeline,
            args=(wav_path, session_id, cancel_event),
            daemon=True,
        )
        thread.start()

    def _run_response_pipeline(
        self,
        wav_path: Path,
        session_id: int,
        cancel_event: threading.Event,
    ) -> None:
        try:
            transcript = self._transcribe(wav_path).strip()
            if cancel_event.is_set():
                return
            print(f"[whisper] {transcript or '(empty)'}")
            if transcript:
                self._answer(transcript, session_id, cancel_event)
        except Exception as exc:
            print(f"[pipeline] {exc}", file=sys.stderr)
        finally:
            with self.response_lock:
                is_active_session = self.active_response_session_id == session_id
                if is_active_session:
                    self.active_response_session_id = None
                    self.active_response_cancel_event = None

            if is_active_session:
                self.piper.set_session(None)
                if self.state == "speaking":
                    self.state = "listening"
                    print("[state] listening")

    def _interrupt_active_response(self) -> None:
        with self.response_lock:
            cancel_event = self.active_response_cancel_event
            self.active_response_session_id = None
            self.active_response_cancel_event = None

        if cancel_event is not None:
            cancel_event.set()
        self.piper.interrupt()

    def _write_wav(self, wav_path: Path, audio: np.ndarray) -> None:
        pcm = np.clip(audio, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)

        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.config.audio.sample_rate)
            wav_file.writeframes(pcm.tobytes())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keyword-gated Raspberry Pi voice assistant using whisper.cpp, llama.cpp, and piper."
    )
    parser.add_argument(
        "--keyword-model",
        type=Path,
        default=Path("./keyword_model/ver1(marvin)/kws2_float32.tflite"),
    )
    parser.add_argument(
        "--whisper-cli",
        type=Path,
        default=Path("whisper.cpp/build/bin/whisper-cli"),
    )
    parser.add_argument(
        "--whisper-model",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--llama-url",
        default="http://127.0.0.1:8080",
    )
    parser.add_argument(
        "--llama-model",
        default="local-model",
    )
    parser.add_argument(
        "--piper-cli",
        type=Path,
        default=Path("piper"),
    )
    parser.add_argument(
        "--piper-model",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=Path("recordings"),
    )
    parser.add_argument(
        "--reply-wav",
        type=Path,
        default=Path("reply.wav"),
    )
    parser.add_argument(
        "--keyword-threshold",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--keyword-trigger-rms",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--record-trigger-rms",
        type=float,
        default=0.025,
    )
    parser.add_argument(
        "--silence-rms",
        type=float,
        default=0.012,
    )
    parser.add_argument(
        "--silence-seconds",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--armed-timeout-seconds",
        type=float,
        default=8.0,
    )
    parser.add_argument(
        "--language",
        default="en",
    )
    parser.add_argument(
        "--piper-sample-rate",
        type=int,
        default=22050,
    )
    parser.add_argument(
        "--aplay-device",
        default="hw:3,0",
    )
    parser.add_argument(
        "--input-sample-rate",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--input-device",
        default=None,
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List sounddevice devices and exit.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    base_dir = Path(__file__).resolve().parent

    def resolve_local_path(path: Path) -> Path:
        if path.is_absolute():
            return path
        candidate = base_dir / path
        if candidate.exists():
            return candidate
        return path

    input_device = args.input_device
    if input_device is not None:
        try:
            input_device = int(input_device)
        except ValueError:
            pass

    if args.input_sample_rate is None:
        device_info = sd.query_devices(input_device, "input")
        input_sample_rate = int(device_info["default_samplerate"])
    else:
        input_sample_rate = args.input_sample_rate

    audio = AudioConfig(
        input_sample_rate=input_sample_rate,
        input_device=input_device,
        keyword_trigger_rms=args.keyword_trigger_rms,
        record_trigger_rms=args.record_trigger_rms,
        silence_rms=args.silence_rms,
        silence_seconds=args.silence_seconds,
        armed_timeout_seconds=args.armed_timeout_seconds,
    )
    keyword = KeywordConfig(
        model_path=resolve_local_path(args.keyword_model),
        threshold=args.keyword_threshold,
    )
    whisper = WhisperConfig(
        cli_path=resolve_local_path(args.whisper_cli),
        model_path=resolve_local_path(args.whisper_model),
        language=args.language,
    )
    llama = LlamaConfig(
        server_url=args.llama_url,
        model_name=args.llama_model,
    )
    piper = PiperConfig(
        cli_path=resolve_local_path(args.piper_cli),
        model_path=resolve_local_path(args.piper_model),
        sample_rate=args.piper_sample_rate,
        aplay_device=args.aplay_device,
        output_wav_path=resolve_local_path(args.reply_wav),
    )
    return AppConfig(
        audio=audio,
        keyword=keyword,
        whisper=whisper,
        llama=llama,
        piper=piper,
        recordings_dir=args.recordings_dir,
    )


def print_input_devices() -> None:
    devices = sd.query_devices()
    default_input, _default_output = sd.default.device

    print("Available sounddevice input devices:")
    for index, device in enumerate(devices):
        max_input_channels = int(device["max_input_channels"])
        if max_input_channels <= 0:
            continue

        default_marker = " (default)" if index == default_input else ""
        print(
            f"[{index}] {device['name']} | "
            f"inputs={max_input_channels} | "
            f"default_sr={int(device['default_samplerate'])}"
            f"{default_marker}"
        )


def validate_paths(config: AppConfig) -> None:
    required_files = [
        config.keyword.model_path,
        config.whisper.model_path,
        config.piper.model_path,
    ]
    missing = [path for path in required_files if not path.exists()]

    whisper_cli_exists = config.whisper.cli_path.exists() or shutil.which(
        str(config.whisper.cli_path)
    )
    if not whisper_cli_exists:
        missing.append(config.whisper.cli_path)

    piper_cli_exists = config.piper.cli_path.exists() or shutil.which(
        str(config.piper.cli_path)
    )
    if not piper_cli_exists:
        missing.append(config.piper.cli_path)

    if missing:
        raise FileNotFoundError(
            "Missing required paths:\n" + "\n".join(f"- {path}" for path in missing)
        )


def main() -> int:
    args = parse_args()

    if args.list_devices:
        print_input_devices()
        return 0

    config = build_config(args)

    try:
        validate_paths(config)
        assistant = VoiceAssistant(config)
        assistant.run()
    except Exception as exc:
        print(f"Fatal error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
