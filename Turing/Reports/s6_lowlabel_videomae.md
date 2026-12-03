# Probe stability report

## Collapse rate and scores per setting

1 of 40 runs collapsed overall.

| setting | experiment | labels | runs | collapsed | diverged | val mAP50 (all) | val mAP50 (healthy) | Vehicle AP (healthy) | train mAP50 (all) |
|---|---|---|---|---|---|---|---|---|---|
| lowlabel | a_imagenet | 10% | 10 | 0 | 0 | 0.122 ± 0.015 | 0.122 ± 0.015 | 0.340 ± 0.035 | 0.876 ± 0.041 |
| lowlabel | a_imagenet | 100% | 10 | 0 | 0 | 0.258 ± 0.011 | 0.258 ± 0.011 | 0.566 ± 0.008 | 0.459 ± 0.022 |
| lowlabel | e2d_weighted | 10% | 10 | 0 | 0 | 0.113 ± 0.019 | 0.113 ± 0.019 | 0.313 ± 0.042 | 0.855 ± 0.055 |
| lowlabel | e2d_weighted | 100% | 10 | 1 | 0 | 0.204 ± 0.090 | 0.222 ± 0.075 | 0.502 ± 0.165 | 0.404 ± 0.142 |

## Difference to a_imagenet (same seed and labels, healthy runs only)

Positive = better than the reference. *p* = two-sided sign test on the pairs (below 0.05: unlikely to be chance; needs about 6+ pairs to be possible at all).

| setting | experiment | labels | pairs | Δ val mAP50 | Δ Vehicle AP | beats ref | p (mAP) | p (Vehicle) |
|---|---|---|---|---|---|---|---|---|
| lowlabel | e2d_weighted | 10% | 10 | -0.009 ± 0.012 | -0.027 ± 0.017 | 1/10 | 0.021 | 0.002 |
| lowlabel | e2d_weighted | 100% | 9 | -0.036 ± 0.068 | -0.064 ± 0.165 | 2/9 | 0.180 | 0.180 |
