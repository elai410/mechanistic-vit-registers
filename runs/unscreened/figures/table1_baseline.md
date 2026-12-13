**ViT-S/14 with registers, natural photos (n = 3669)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 1.000 |  |  | 0.942 |  |  | 1.000 |
| their own values (check) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.942 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.957 | -0.043 [-0.050, -0.036] | changed | 0.810 | -0.132 [-0.142, -0.122] | changed | 0.688 |
| their mean | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.944 | +0.002 [-0.001, +0.005] | flat | 0.992 |
| noise | 1.000 | +0.000 [+0.000, +0.001] | flat | 0.943 | +0.001 [-0.002, +0.004] | flat | 0.990 |
| another photo's registers | 1.000 | +0.000 [+0.000, +0.001] | flat | 0.941 | -0.001 [-0.005, +0.002] | flat | 0.985 |
| CLS held at its mean (reference) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.942 | +0.000 [-0.005, +0.004] | flat | 0.953 |

**ViT-S/14 with registers, composites (n = 1480)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 0.944 |  |  | 0.816 |  |  | 1.000 |
| their own values (check) | 0.944 | +0.000 [+0.000, +0.000] | flat | 0.816 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.668 | -0.276 [-0.355, -0.198] | changed | 0.475 | -0.341 [-0.416, -0.260] | changed | 0.449 |
| their mean | 0.954 | +0.010 [-0.002, +0.027] | inconclusive | 0.839 | +0.023 [-0.003, +0.053] | inconclusive | 0.971 |
| noise | 0.954 | +0.010 [-0.002, +0.028] | inconclusive | 0.834 | +0.018 [-0.007, +0.047] | inconclusive | 0.971 |
| another photo's registers | 0.953 | +0.009 [-0.006, +0.026] | inconclusive | 0.816 | +0.000 [-0.022, +0.027] | inconclusive | 0.968 |
| CLS held at its mean (reference) | 0.963 | +0.019 [-0.000, +0.042] | inconclusive | 0.849 | +0.034 [-0.003, +0.075] | inconclusive | 0.867 |
