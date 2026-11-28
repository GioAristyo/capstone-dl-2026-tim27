# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | MFCC + RF/SVM (pembanding non-DL) | 1 | 0.2444 | 0.2247 | — | 0 | cpu laptop |
| 123450008 | tl | 1 | 0.3556 | 0.3148 | nan | 15 | cpu laptop |
| 123450036 | cnn | 1 | 0.4222 | 0.3704 | nan | 4 | cpu laptop |
| 123450061 | ae | 1 | 0.4667 | 0.4486 | nan | 9 | cpu laptop |
| 123450065 | trf | 1 | 0.3333 | 0.2746 | nan | 5 | cpu laptop |
