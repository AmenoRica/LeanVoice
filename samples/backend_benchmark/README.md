# Backend Benchmark Samples

This folder contains small benchmark inputs and outputs used to compare LeanVoice stretch backends.

## License

The LeanVoice source code is MIT licensed. The files in this `samples/` tree are not covered by the MIT license.

The included presidential-recording samples are sourced from the Presidential Archives speech audio records and should be used under the source data's own terms and attribution requirements.

YouTube-derived local test files are intentionally not included in git.

## Included Presidential Samples

| ID | Speaker | Title | Source | Original |
|---|---|---|---|---:|
| `pres_01_rhee` | 이승만 | 이승만 취임선서 | 대통령기록관 | 0:31 |
| `pres_03_choi` | 최규하 | 대통령 인사 | 대통령기록관 | 11:22 |
| `pres_05_roh_tae_woo` | 노태우 | 노태우 대통령 동남아순방7 | 대통령기록관 | 18:25 |
| `pres_06_kim_young_sam` | 김영삼 | LA교민 리셉션 | 대통령기록관 | 20:08 |

## Outputs

Each included sample has generated outputs under:

- `outputs/rubberband/`
- `outputs/ffmpeg/`
- `outputs/librosa/`

See `backend_results.csv` for runtime, compression ratio, and adaptive speech speed details.
