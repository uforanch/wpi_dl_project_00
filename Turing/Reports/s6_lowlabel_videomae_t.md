# Probe stability report

## Collapse rate and scores per setting

1 of 40 runs collapsed overall.

| setting | experiment | labels | runs | collapsed | diverged | val mAP50 (all) | val mAP50 (healthy) | Vehicle AP (healthy) | train mAP50 (all) |
|---|---|---|---|---|---|---|---|---|---|
| lowlabel | a_imagenet | 10% | 10 | 1 | 0 | 0.107 ± 0.038 | 0.118 ± 0.017 | 0.326 ± 0.022 | 0.821 ± 0.178 |
| lowlabel | a_imagenet | 100% | 10 | 0 | 0 | 0.256 ± 0.008 | 0.256 ± 0.008 | 0.568 ± 0.007 | 0.478 ± 0.007 |
| lowlabel | e2d_weighted | 10% | 10 | 0 | 0 | 0.113 ± 0.013 | 0.113 ± 0.013 | 0.313 ± 0.030 | 0.867 ± 0.044 |
| lowlabel | e2d_weighted | 100% | 10 | 0 | 0 | 0.266 ± 0.012 | 0.266 ± 0.012 | 0.560 ± 0.011 | 0.479 ± 0.026 |

## Difference to a_imagenet (same seed and labels, healthy runs only)

Positive = better than the reference. *p* = two-sided sign test on the pairs (below 0.05: unlikely to be chance; needs about 6+ pairs to be possible at all).

| setting | experiment | labels | pairs | Δ val mAP50 | Δ Vehicle AP | beats ref | p (mAP) | p (Vehicle) |
|---|---|---|---|---|---|---|---|---|
| lowlabel | e2d_weighted | 10% | 9 | -0.007 ± 0.009 | -0.019 ± 0.016 | 2/9 | 0.180 | 0.039 |
| lowlabel | e2d_weighted | 100% | 10 | 0.010 ± 0.012 | -0.008 ± 0.011 | 8/10 | 0.109 | 0.344 |
