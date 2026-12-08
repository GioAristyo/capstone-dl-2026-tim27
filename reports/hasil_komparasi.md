# Hasil komparasi (dibangkitkan run_all.py)

Konsistensi `data_hash`: ffebe59be53b2e127336c283cfbfa3ce

## Ringkasan (rerata ± simpangan baku)

| NIM | Model | n_seed | val_acc | val_macro_f1 | test_acc | durasi rerata (s) | perangkat | data_hash |
|---|---|---|---|---|---|---|---|---|
| baseline | MFCC + RF/SVM (pembanding non-DL) | 3 | 0.2444 ± 0.0222 | 0.2252 ± 0.0130 | — | 0.6 | cpu laptop | `ffebe59b…` |
| 123450008 | tl | 3 | 0.3037 ± 0.0463 | 0.2503 ± 0.0586 | — | 22.3 | cpu laptop | `ffebe59b…` |
| 123450036 | cnn | 3 | 0.4000 ± 0.0588 | 0.3546 ± 0.0405 | — | 6.0 | cpu laptop | `ffebe59b…` |
| 123450061 | ae | 3 | 0.4444 ± 0.0385 | 0.4228 ± 0.0507 | — | 16.4 | cpu laptop | `ffebe59b…` |
| 123450065 | trf | 3 | 0.4074 ± 0.0128 | 0.3715 ± 0.0473 | — | 8.5 | cpu laptop | `ffebe59b…` |

## Rincian per seed

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat | data_hash |
|---|---|---|---|---|---|---|---|---|
| baseline | MFCC + RF/SVM (pembanding non-DL) | 1 | 0.2444 | 0.2247 | — | 0.7 | cpu laptop | `ffebe59b…` |
| baseline | MFCC + RF/SVM (pembanding non-DL) | 2 | 0.2222 | 0.2123 | — | 0.6 | cpu laptop | `ffebe59b…` |
| baseline | MFCC + RF/SVM (pembanding non-DL) | 3 | 0.2667 | 0.2384 | — | 0.5 | cpu laptop | `ffebe59b…` |
| 123450008 | tl | 1 | 0.3556 | 0.3148 | — | 23.2 | cpu laptop | `ffebe59b…` |
| 123450008 | tl | 2 | 0.2667 | 0.2002 | — | 22.2 | cpu laptop | `ffebe59b…` |
| 123450008 | tl | 3 | 0.2889 | 0.2359 | — | 21.4 | cpu laptop | `ffebe59b…` |
| 123450036 | cnn | 1 | 0.4222 | 0.3704 | — | 6.1 | cpu laptop | `ffebe59b…` |
| 123450036 | cnn | 2 | 0.3333 | 0.3086 | — | 5.8 | cpu laptop | `ffebe59b…` |
| 123450036 | cnn | 3 | 0.4444 | 0.3847 | — | 6.0 | cpu laptop | `ffebe59b…` |
| 123450061 | ae | 1 | 0.4667 | 0.4486 | — | 13.3 | cpu laptop | `ffebe59b…` |
| 123450061 | ae | 2 | 0.4000 | 0.3645 | — | 17.6 | cpu laptop | `ffebe59b…` |
| 123450061 | ae | 3 | 0.4667 | 0.4554 | — | 18.2 | cpu laptop | `ffebe59b…` |
| 123450065 | trf | 1 | 0.4222 | 0.4044 | — | 9.9 | cpu laptop | `ffebe59b…` |
| 123450065 | trf | 2 | 0.4000 | 0.3927 | — | 7.7 | cpu laptop | `ffebe59b…` |
| 123450065 | trf | 3 | 0.4000 | 0.3173 | — | 7.8 | cpu laptop | `ffebe59b…` |
