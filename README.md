# LeanVoice

LeanVoice is a small Python CLI that compacts speech audio for time-billed STT services.

It keeps spoken content intelligible, shortens non-speech gaps aggressively, and adapts speech speed by speaking density.

## Install

```bash
./install.sh
```

## Use

```bash
./use.sh -i input.wav
```

Multiple files are processed in parallel:

```bash
./use.sh -i first.wav second.mp3 third.m4a -o outputs/ -j 3
```

Options:

```bash
-i, --input       One or more input audio paths
-o, --output      Output path for one file, or output directory for multiple files
-s, --speed       Compression level: 1 gentle, 2 default, 3 strong. Default: 2
--stretch-backend auto|rubberband|ffmpeg|librosa
-j, --jobs        Parallel jobs for multiple inputs. Default: auto
```

Examples:

```bash
./use.sh -i meeting.wav -s 2
./use.sh -i meeting.wav -o meeting_lean.wav -s 3
./use.sh -i meeting.wav --stretch-backend ffmpeg
./use.sh -i a.wav b.wav c.wav -o lean_outputs/ -j 3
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

## Notes

- Speech is compressed with pitch-preserving time stretching.
- Dense, fast speech is sped up less; sparse, slow speech is sped up more.
- Nearby speech fragments are merged before stretching, and very short fragments are left untouched to reduce artifacts.
- `auto` prefers Rubber Band CLI, then FFmpeg `atempo`, then librosa.
- The CLI shows stage progress, elapsed time, and ETA while compacting audio.
- Silence and breath-like gaps are shortened more aggressively than speech.
- Audio test files and local virtual environments are ignored by git.

## License

LeanVoice source code and documentation are licensed under the MIT License.

Files under `samples/`, including audio inputs and generated benchmark outputs, are not covered by the MIT License. They remain subject to their original source terms and attribution requirements.
