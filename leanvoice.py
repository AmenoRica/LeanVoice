#!/usr/bin/env python3
"""
LeanVoice: speech-first audio compaction for time-billed STT services.

The script denoises an input recording, detects speech regions, time-stretches
speech without changing pitch, and aggressively shortens non-speech gaps.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


librosa = None
np = None
nr = None
sf = None


def require_audio_dependencies(denoise: bool) -> None:
    global librosa, np, nr, sf
    required = (librosa, np, sf) if not denoise else (librosa, np, nr, sf)
    if all(module is not None for module in required):
        return

    try:
        import librosa as librosa_module
        import numpy as numpy_module
        import soundfile as soundfile_module
        noisereduce_module = nr
        if denoise:
            import noisereduce as noisereduce_module
    except ModuleNotFoundError as exc:
        missing = exc.name or "required package"
        package_list = "librosa soundfile numpy"
        if denoise:
            package_list += " noisereduce"
        print(
            f"Missing dependency: {missing}\n\n"
            "Install dependencies with:\n"
            f"  python -m pip install {package_list}\n",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    librosa = librosa_module
    np = numpy_module
    nr = noisereduce_module
    sf = soundfile_module


@dataclass(frozen=True)
class CompressionProfile:
    speech_speed: float
    speech_min_speed: float
    speech_max_speed: float
    silence_keep: float
    max_silence_ms: int
    min_silence_ms: int
    merge_gap_ms: int
    min_speech_stretch_ms: int
    top_db: int


@dataclass(frozen=True)
class AdaptiveStats:
    speech_segments: int
    avg_speech_speed: float
    min_speech_speed: float
    max_speech_speed: float


LEVEL_PROFILES = {
    1: CompressionProfile(
        speech_speed=1.20,
        speech_min_speed=1.05,
        speech_max_speed=1.35,
        silence_keep=0.45,
        max_silence_ms=450,
        min_silence_ms=120,
        merge_gap_ms=500,
        min_speech_stretch_ms=900,
        top_db=34,
    ),
    2: CompressionProfile(
        speech_speed=1.45,
        speech_min_speed=1.15,
        speech_max_speed=1.55,
        silence_keep=0.25,
        max_silence_ms=280,
        min_silence_ms=80,
        merge_gap_ms=700,
        min_speech_stretch_ms=1000,
        top_db=32,
    ),
    3: CompressionProfile(
        speech_speed=1.70,
        speech_min_speed=1.30,
        speech_max_speed=1.85,
        silence_keep=0.12,
        max_silence_ms=160,
        min_silence_ms=50,
        merge_gap_ms=600,
        min_speech_stretch_ms=900,
        top_db=30,
    ),
}

WRITABLE_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Denoise and compact speech audio for time-billed STT services. "
            "Speech is sped up moderately while silent gaps are compressed heavily."
        )
    )
    parser.add_argument("-i", "--input", required=True, help="원본 오디오 파일 경로")
    parser.add_argument(
        "-o",
        "--output",
        help=(
            "압축 오디오 저장 경로. 생략 시 입력 파일 옆에 *_lean 확장자로 저장합니다 "
            "(일반 컨테이너가 아니면 WAV 사용)."
        ),
    )
    parser.add_argument(
        "-s",
        "--speed",
        type=float,
        default=2,
        help=(
            "압축 강도. 1=부드럽게, 2=기본, 3=최대. "
            "그 외 숫자는 목표 압축 강도에 맞춰 자동 보정합니다. 기본값: 2"
        ),
    )
    parser.add_argument(
        "--no-denoise",
        action="store_true",
        help="잡음 제거를 건너뜁니다.",
    )
    parser.add_argument(
        "--stretch-backend",
        choices=("auto", "rubberband", "ffmpeg", "librosa"),
        default="auto",
        help=(
            "발화 배속 백엔드. auto는 rubberband CLI, ffmpeg atempo, librosa 순서로 사용합니다. "
            "기본값: auto"
        ),
    )
    return parser.parse_args()


def choose_output_path(input_path: Path, output: str | None) -> Path:
    if output:
        return Path(output).expanduser()

    suffix = input_path.suffix.lower()
    if suffix not in WRITABLE_SUFFIXES:
        suffix = ".wav"
    return input_path.with_name(f"{input_path.stem}_lean{suffix}")


def profile_from_speed(speed: float) -> CompressionProfile:
    rounded = int(speed)
    if math.isclose(speed, rounded) and rounded in LEVEL_PROFILES:
        return LEVEL_PROFILES[rounded]

    target = min(max(speed, 1.0), 4.0)
    speech_speed = min(max(1.0 + (target - 1.0) * 0.35, 1.05), 2.05)
    speech_min_speed = max(1.0, speech_speed - 0.30)
    speech_max_speed = min(1.90, speech_speed + 0.20)
    silence_keep = min(max(0.60 / target, 0.08), 0.60)
    max_silence_ms = int(min(max(650 / target, 100), 650))
    min_silence_ms = int(min(max(180 / target, 40), 180))
    merge_gap_ms = int(min(max(900 / target, 400), 900))
    min_speech_stretch_ms = int(min(max(1200 / target, 800), 1200))
    top_db = int(min(max(36 - target * 2, 26), 36))
    return CompressionProfile(
        speech_speed=speech_speed,
        speech_min_speed=speech_min_speed,
        speech_max_speed=speech_max_speed,
        silence_keep=silence_keep,
        max_silence_ms=max_silence_ms,
        min_silence_ms=min_silence_ms,
        merge_gap_ms=merge_gap_ms,
        min_speech_stretch_ms=min_speech_stretch_ms,
        top_db=top_db,
    )


def format_duration(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:d}:{sec:02d}"


def apply_denoise(y: np.ndarray, sr: int) -> np.ndarray:
    # Stationary-ish background is estimated from the quietest tenth of frames.
    frame_length = min(2048, max(256, int(sr * 0.046)))
    hop_length = max(128, frame_length // 4)
    frame_rms = librosa.feature.rms(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    if frame_rms.size == 0:
        return y

    quiet_threshold = np.percentile(frame_rms, 10)
    quiet_frames = frame_rms <= quiet_threshold
    mask = np.zeros_like(y, dtype=bool)
    for idx, is_quiet in enumerate(quiet_frames):
        if not is_quiet:
            continue
        start = idx * hop_length
        stop = min(start + frame_length, y.size)
        mask[start:stop] = True

    noise_clip = y[mask]
    if noise_clip.size < sr // 2:
        noise_clip = None

    reduced = nr.reduce_noise(y=y, sr=sr, y_noise=noise_clip, stationary=False)
    return np.asarray(reduced, dtype=np.float32)


def fade_edges(chunk: np.ndarray, sr: int, fade_ms: float = 5.0) -> np.ndarray:
    if chunk.size == 0:
        return chunk
    fade_len = min(int(sr * fade_ms / 1000), chunk.size // 2)
    if fade_len <= 1:
        return chunk

    out = chunk.copy()
    fade_in = np.linspace(0.0, 1.0, fade_len, dtype=out.dtype)
    fade_out = np.linspace(1.0, 0.0, fade_len, dtype=out.dtype)
    out[:fade_len] *= fade_in
    out[-fade_len:] *= fade_out
    return out


def bundled_ffmpeg_path() -> str | None:
    env_path = os.environ.get("LEANVOICE_FFMPEG")
    if env_path and Path(env_path).exists():
        return env_path

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    try:
        import imageio_ffmpeg
    except ModuleNotFoundError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


def describe_stretch_backend(backend: str) -> str:
    if backend == "rubberband":
        return "rubberband"
    if backend == "ffmpeg":
        return "ffmpeg atempo"
    if backend == "librosa":
        return "librosa phase vocoder"

    if shutil.which("rubberband"):
        return "auto -> rubberband"
    if bundled_ffmpeg_path():
        return "auto -> ffmpeg atempo"
    return "auto -> librosa phase vocoder"


def run_command_stretch(
    chunk: np.ndarray,
    sr: int,
    rate: float,
    command: list[str],
) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="leanvoice_") as tmpdir:
        input_path = Path(tmpdir) / "input.wav"
        output_path = Path(tmpdir) / "output.wav"
        sf.write(input_path, chunk.astype(np.float32), sr)
        subprocess.run(
            [arg.format(input=input_path, output=output_path, rate=rate) for arg in command],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        stretched, _ = sf.read(output_path, dtype="float32", always_2d=False)
    return np.asarray(stretched, dtype=np.float32)


def rubberband_time_stretch(chunk: np.ndarray, sr: int, rate: float) -> np.ndarray:
    rubberband = shutil.which("rubberband")
    if not rubberband:
        raise RuntimeError("rubberband CLI not found")
    return run_command_stretch(
        chunk,
        sr,
        rate,
        [rubberband, "--tempo", "{rate}", "--fine", "{input}", "{output}"],
    )


def ffmpeg_time_stretch(chunk: np.ndarray, sr: int, rate: float) -> np.ndarray:
    ffmpeg = bundled_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    return run_command_stretch(
        chunk,
        sr,
        rate,
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            "{input}",
            "-filter:a",
            "atempo={rate}",
            "{output}",
        ],
    )


def librosa_time_stretch(chunk: np.ndarray, rate: float) -> np.ndarray:
    stretched = librosa.effects.time_stretch(chunk.astype(np.float32), rate=rate)
    return np.asarray(stretched, dtype=np.float32)


def time_stretch(chunk: np.ndarray, sr: int, rate: float, backend: str) -> np.ndarray:
    if chunk.size < 2048 or math.isclose(rate, 1.0):
        return chunk.copy()

    backends = [backend]
    if backend == "auto":
        backends = ["rubberband", "ffmpeg", "librosa"]

    for selected in backends:
        try:
            if selected == "rubberband":
                return rubberband_time_stretch(chunk, sr, rate)
            if selected == "ffmpeg":
                return ffmpeg_time_stretch(chunk, sr, rate)
            if selected == "librosa":
                return librosa_time_stretch(chunk, rate)
        except (OSError, RuntimeError, subprocess.CalledProcessError):
            if backend != "auto":
                raise

    return librosa_time_stretch(chunk, rate)


def estimate_speech_pulse_rate(chunk: np.ndarray, sr: int) -> float:
    """Estimate speaking density from amplitude-envelope peaks per second."""
    duration = chunk.size / sr
    if duration < 0.35:
        return 0.0

    frame_length = min(1024, max(256, int(sr * 0.032)))
    hop_length = max(128, frame_length // 4)
    envelope = librosa.feature.rms(
        y=chunk,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    if envelope.size < 3:
        return 0.0

    peak = float(np.percentile(envelope, 95))
    if peak <= 1e-8:
        return 0.0

    envelope = envelope / peak
    if envelope.size >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5
        envelope = np.convolve(envelope, kernel, mode="same")

    threshold = max(float(np.percentile(envelope, 55)), 0.18)
    min_gap = max(1, int(0.12 * sr / hop_length))
    count = 0
    last_peak = -min_gap

    for idx in range(1, envelope.size - 1):
        if idx - last_peak < min_gap:
            continue
        if envelope[idx] < threshold:
            continue
        if envelope[idx] >= envelope[idx - 1] and envelope[idx] > envelope[idx + 1]:
            count += 1
            last_peak = idx

    return count / duration


def adaptive_speech_speed(chunk: np.ndarray, sr: int, profile: CompressionProfile) -> float:
    pulse_rate = estimate_speech_pulse_rate(chunk, sr)
    if pulse_rate <= 0:
        return profile.speech_speed

    # Around 4 envelope pulses/sec is treated as normal conversational density.
    # Slower, sparse speech gets more compression; fast, dense speech gets less.
    target_rate = 4.0
    adjustment = (target_rate - pulse_rate) * 0.12
    speed = profile.speech_speed + adjustment
    return float(np.clip(speed, profile.speech_min_speed, profile.speech_max_speed))


def compress_silence(gap: np.ndarray, sr: int, profile: CompressionProfile) -> np.ndarray:
    if gap.size == 0:
        return gap

    target_len = int(gap.size * profile.silence_keep)
    max_len = int(sr * profile.max_silence_ms / 1000)
    min_len = int(sr * profile.min_silence_ms / 1000)
    keep_len = min(target_len, max_len)

    if gap.size >= min_len:
        keep_len = max(keep_len, min_len)
    keep_len = min(keep_len, gap.size)

    if keep_len <= 0:
        return np.empty(0, dtype=np.float32)

    mid = gap.size // 2
    start = max(0, mid - keep_len // 2)
    stop = start + keep_len
    return fade_edges(gap[start:stop].astype(np.float32), sr)


def merge_speech_intervals(
    intervals: np.ndarray,
    sr: int,
    merge_gap_ms: int,
) -> np.ndarray:
    if len(intervals) == 0:
        return intervals

    max_gap = int(sr * merge_gap_ms / 1000)
    merged: list[list[int]] = [[int(intervals[0][0]), int(intervals[0][1])]]

    for start, stop in intervals[1:]:
        start = int(start)
        stop = int(stop)
        previous = merged[-1]
        if start - previous[1] <= max_gap:
            previous[1] = stop
        else:
            merged.append([start, stop])

    return np.asarray(merged, dtype=int)


def make_adaptive_stats(speeds: list[tuple[float, float]]) -> AdaptiveStats:
    if not speeds:
        return AdaptiveStats(0, 0.0, 0.0, 0.0)

    total_duration = sum(duration for _, duration in speeds)
    if total_duration <= 0:
        avg_speed = sum(speed for speed, _ in speeds) / len(speeds)
    else:
        avg_speed = sum(speed * duration for speed, duration in speeds) / total_duration

    values = [speed for speed, _ in speeds]
    return AdaptiveStats(
        speech_segments=len(speeds),
        avg_speech_speed=avg_speed,
        min_speech_speed=min(values),
        max_speech_speed=max(values),
    )


def smart_compact(
    y: np.ndarray,
    sr: int,
    profile: CompressionProfile,
    stretch_backend: str,
) -> tuple[np.ndarray, AdaptiveStats]:
    intervals = librosa.effects.split(
        y,
        top_db=profile.top_db,
        frame_length=2048,
        hop_length=512,
    )
    intervals = merge_speech_intervals(intervals, sr, profile.merge_gap_ms)

    if len(intervals) == 0:
        compacted = time_stretch(
            y,
            sr=sr,
            rate=max(profile.speech_speed, 1.0),
            backend=stretch_backend,
        )
        stats = AdaptiveStats(1, profile.speech_speed, profile.speech_speed, profile.speech_speed)
        return compacted, stats

    parts: list[np.ndarray] = []
    speeds: list[tuple[float, float]] = []
    cursor = 0
    for start, stop in intervals:
        if start > cursor:
            parts.append(compress_silence(y[cursor:start], sr, profile))

        speech = y[start:stop].astype(np.float32)
        if speech.size < int(sr * profile.min_speech_stretch_ms / 1000):
            speed = 1.0
        else:
            speed = adaptive_speech_speed(speech, sr, profile)
        speeds.append((speed, speech.size / sr))
        speech = fade_edges(
            time_stretch(speech, sr=sr, rate=speed, backend=stretch_backend),
            sr,
        )
        parts.append(speech)
        cursor = stop

    if cursor < y.size:
        parts.append(compress_silence(y[cursor:], sr, profile))

    non_empty = [part for part in parts if part.size > 0]
    if not non_empty:
        return np.empty(0, dtype=np.float32), make_adaptive_stats(speeds)
    return np.concatenate(non_empty).astype(np.float32), make_adaptive_stats(speeds)


def normalize_peak(y: np.ndarray, original_peak: float) -> np.ndarray:
    if y.size == 0:
        return y
    peak = float(np.max(np.abs(y)))
    if peak <= 0:
        return y

    target_peak = min(max(original_peak, 0.5), 0.98)
    if peak > target_peak:
        y = y * (target_peak / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def process_audio(
    input_path: Path,
    output_path: Path,
    profile: CompressionProfile,
    denoise: bool,
    stretch_backend: str,
) -> tuple[float, float]:
    y, sr = librosa.load(input_path, sr=None, mono=True)
    y = np.asarray(y, dtype=np.float32)
    original_peak = float(np.max(np.abs(y))) if y.size else 0.0
    original_duration = librosa.get_duration(y=y, sr=sr)

    if denoise:
        print("Noise reduction: on")
        y = apply_denoise(y, sr)
    else:
        print("Noise reduction: off")

    compacted, stats = smart_compact(y, sr, profile, stretch_backend)
    if stats.speech_segments:
        print(
            "Adaptive speech: "
            f"{stats.speech_segments} segments, "
            f"avg x{stats.avg_speech_speed:.2f}, "
            f"range x{stats.min_speech_speed:.2f}-x{stats.max_speech_speed:.2f}"
        )
    compacted = normalize_peak(compacted, original_peak)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, compacted, sr)

    output_duration = librosa.get_duration(y=compacted, sr=sr)
    return original_duration, output_duration


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser()
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2

    output_path = choose_output_path(input_path, args.output)
    profile = profile_from_speed(args.speed)
    require_audio_dependencies(denoise=not args.no_denoise)

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(
        "Profile: "
        f"adaptive speech x{profile.speech_min_speed:.2f}-{profile.speech_max_speed:.2f} "
        f"(base x{profile.speech_speed:.2f}), "
        f"silence keep {profile.silence_keep:.0%}, "
        f"max silence {profile.max_silence_ms}ms, "
        f"merge gaps <= {profile.merge_gap_ms}ms"
    )
    print(f"Stretch backend: {describe_stretch_backend(args.stretch_backend)}")

    original_duration, output_duration = process_audio(
        input_path=input_path,
        output_path=output_path,
        profile=profile,
        denoise=not args.no_denoise,
        stretch_backend=args.stretch_backend,
    )

    ratio = output_duration / original_duration if original_duration else 0.0
    savings = 1.0 - ratio if original_duration else 0.0

    print("\nDone")
    print(f"Original length:   {format_duration(original_duration)} ({original_duration:.2f}s)")
    print(f"Compressed length: {format_duration(output_duration)} ({output_duration:.2f}s)")
    print(f"Length ratio:      {ratio:.1%}")
    print(f"Estimated saving:  {savings:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
