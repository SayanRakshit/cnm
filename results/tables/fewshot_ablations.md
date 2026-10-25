# Table 3 — few-shot ablations (2 held-out tasks, 6000 steps; closed-form / LR accuracy)

| run | ag_news (closed-form / LR) | snips (closed-form / LR) |
|---|---|---|
| v7_32k: full model | 71.92 / 74.47 | 84.37 / 83.97 |
| v7_16k: 16k rows | 67.38 / 68.62 | 84.17 / 83.83 |
| gen_on: 16k rows | 59.87 / 62.26 | 83.26 / 80.94 |
| gen_off: no general corpus, 16k rows | 44.52 / 45.63 | 76.40 / 73.80 |
| kd_feature: 16k rows, no subword n-grams | 42.81 / 42.78 | 78.54 / 75.20 |
| abl_fs_nogeneral: no general corpus | 48.36 / 47.57 | 81.26 / 80.14 |
| abl_fs_noinit: no closed-form init | 65.17 / 67.13 | 86.00 / 83.26 |
| abl_fs_nostatic: no static path | 67.86 / 69.54 | 83.91 / 82.97 |
| references @ same shots | TF-IDF 62.08 / potion 81.32 | TF-IDF 92.51 / potion 89.43 |
