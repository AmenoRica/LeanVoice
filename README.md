# LeanVoice

LeanVoice is a small Python CLI that preprocesses speech audio for time-billed STT services.

It keeps spoken content intelligible, shortens non-speech gaps aggressively, adapts speech speed by speaking density, and can reduce background noise before compression.

## Install

```bash
./install.sh
```

## Use

```bash
./use.sh -i input.wav
```

Options:

```bash
-i, --input       Input audio path
-o, --output      Output path. Defaults to <input>_lean.wav or matching writable suffix
-s, --speed       Compression level: 1 gentle, 2 default, 3 strong. Default: 2
--no-denoise      Skip noise reduction
--denoise-backend auto|none|noisereduce|deepfilternet
--stretch-backend auto|rubberband|ffmpeg|librosa
```

Examples:

```bash
./use.sh -i meeting.wav -s 2
./use.sh -i meeting.wav -o meeting_lean.wav -s 3
./use.sh -i meeting.wav --no-denoise
./use.sh -i meeting.wav --denoise-backend noisereduce
./use.sh -i meeting.wav --stretch-backend ffmpeg
```

During processing, LeanVoice prints an estimated runtime and a compact progress bar with elapsed time and ETA.
After processing, it prints the original length, compressed length, ratio, and estimated time saving.

## Samples

The repository includes a small backend benchmark set under `samples/backend_benchmark/`.

Included presidential speech inputs:

| ID | Speaker | Title | Source | Original |
|---|---|---|---|---:|
| `pres_01_rhee` | 이승만 | 이승만 취임선서 | 대통령기록관 | 0:31 |
| `pres_03_choi` | 최규하 | 대통령 인사 | 대통령기록관 | 11:22 |
| `pres_05_roh_tae_woo` | 노태우 | 노태우 대통령 동남아순방7 | 대통령기록관 | 18:25 |
| `pres_06_kim_young_sam` | 김영삼 | LA교민 리셉션 | 대통령기록관 | 20:08 |

Backend benchmark outputs are included for `rubberband`, `ffmpeg`, and `librosa`.
See `samples/backend_benchmark/backend_results.csv` for detailed runtime and compression results.

Benchmark summary:

| Backend | Runs | Total runtime | Avg runtime | Avg saving |
|---|---:|---:|---:|---:|
| `rubberband` | 4 | 71.21s | 17.80s | 47.8% |
| `ffmpeg` | 4 | 36.33s | 9.08s | 47.7% |
| `librosa` | 4 | 30.21s | 7.55s | 47.8% |

Denoise benchmark summary:

| Denoise option | Backend used | Runs | Total runtime | Avg saving | Notes |
|---|---|---:|---:|---:|---|
| `none` | none | 4 | 17.78s | 35.6% | Fastest, but VAD keeps more noise as speech |
| `noisereduce` | noisereduce | 4 | 43.45s | 47.7% | Current stable default fallback |
| `auto` | noisereduce | 4 | 46.35s | 47.7% | DeepFilterNet was attempted but fell back in this Python 3.14 test env |
| `deepfilternet` | unavailable | 0 | n/a | n/a | Optional high-quality path; installed CLI failed with current torchaudio API |

See `samples/denoise_benchmark/denoise_results.csv` for per-sample results.

## Notes

- Speech is compressed with pitch-preserving time stretching.
- Dense, fast speech is sped up less; sparse, slow speech is sped up more.
- Nearby speech fragments are merged before stretching, and very short fragments are left untouched to reduce artifacts.
- `auto` denoise tries DeepFilterNet first, then falls back to noisereduce.
- `auto` prefers Rubber Band CLI, then FFmpeg `atempo`, then librosa.
- The CLI shows stage progress, elapsed time, and ETA while compacting audio.
- Silence and breath-like gaps are shortened more aggressively than speech.
- Audio test files and local virtual environments are ignored by git.

## License

LeanVoice source code and documentation are licensed under the MIT License.

Files under `samples/`, including audio inputs and generated benchmark outputs, are not covered by the MIT License. They remain subject to their original source terms and attribution requirements.
