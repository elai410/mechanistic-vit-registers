**ViT-S/14 with registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.043 [0.037, 0.052] | present | 0.043 (11) |  |
| animal differs | registers | 0.005 [0.003, 0.006] | negligible | 0.002 (7) | -0.002 [-0.007, +0.004] |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.008 [0.006, 0.010] | negligible | 0.004 (10) |  |
| animal differs | registers of an unrelated image (sham) | 0.006 [0.001, 0.011] | negligible | 0.003 (7) |  |
| scene differs | CLS | 0.410 [0.369, 0.453] | used | 0.411 (11) |  |
| scene differs | registers | 0.081 [0.067, 0.097] | used | 0.026 (7) | +0.034 [+0.020, +0.050] |
| scene differs | object patches | 0.099 [0.083, 0.118] | used | 0.090 (11) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| scene differs | registers of an unrelated image (sham) | 0.048 [0.032, 0.063] | present | 0.017 (7) |  |

**ViT-S/14 without registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.084 [0.078, 0.092] | used | 0.082 (11) |  |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.009 [0.007, 0.011] | negligible | 0.005 (10) |  |
| scene differs | CLS | 0.218 [0.196, 0.240] | used | 0.185 (11) |  |
| scene differs | object patches | 0.116 [0.098, 0.134] | used | 0.094 (11) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |

**ViT-B/14 with registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.101 [0.090, 0.111] | used | 0.100 (11) |  |
| animal differs | registers | 0.005 [0.003, 0.006] | negligible | 0.003 (10) | -0.002 [-0.007, +0.004] |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.009 [0.006, 0.014] | negligible | 0.006 (11) |  |
| animal differs | registers of an unrelated image (sham) | 0.007 [0.001, 0.012] | negligible | 0.002 (10) |  |
| scene differs | CLS | 0.233 [0.204, 0.267] | used | 0.234 (11) |  |
| scene differs | registers | 0.087 [0.067, 0.111] | used | 0.060 (10) | +0.030 [+0.009, +0.053] |
| scene differs | object patches | 0.086 [0.069, 0.107] | used | 0.063 (11) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| scene differs | registers of an unrelated image (sham) | 0.057 [0.035, 0.084] | present | 0.039 (10) |  |

**ViT-B/14 without registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.379 [0.350, 0.409] | used | 0.376 (11) |  |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.008 [0.005, 0.011] | negligible | 0.005 (11) |  |
| scene differs | CLS | 0.330 [0.292, 0.373] | used | 0.268 (11) |  |
| scene differs | object patches | 0.117 [0.097, 0.136] | used | 0.078 (10) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |

**ViT-L/14 with registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.741 [0.707, 0.772] | used | 0.488 (22) |  |
| animal differs | registers | 0.008 [0.005, 0.011] | negligible | 0.003 (20) | -0.006 [-0.015, +0.004] |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.014 [0.008, 0.021] | inconclusive | 0.008 (22) |  |
| animal differs | registers of an unrelated image (sham) | 0.014 [0.005, 0.023] | inconclusive | 0.004 (22) |  |
| scene differs | CLS | 0.387 [0.340, 0.435] | used | 0.259 (22) |  |
| scene differs | registers | 0.183 [0.152, 0.219] | used | 0.080 (22) | +0.071 [+0.032, +0.114] |
| scene differs | object patches | 0.075 [0.058, 0.095] | used | 0.037 (18) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| scene differs | registers of an unrelated image (sham) | 0.111 [0.075, 0.162] | used | 0.047 (22) |  |

**ViT-L/14 without registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.533 [0.500, 0.567] | used | 0.169 (22) |  |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.013 [0.008, 0.020] | negligible | 0.008 (22) |  |
| scene differs | CLS | 0.508 [0.467, 0.549] | used | 0.236 (22) |  |
| scene differs | object patches | 0.120 [0.096, 0.147] | used | 0.066 (22) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |

**ViT-g/14 with registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.908 [0.893, 0.922] | used | 0.462 (36) |  |
| animal differs | registers | 0.003 [0.002, 0.006] | negligible | 0.003 (32) | +0.003 [-0.004, +0.012] |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.010 [0.003, 0.018] | negligible | 0.005 (32) |  |
| animal differs | registers of an unrelated image (sham) | 0.000 [-0.007, 0.007] | negligible | 0.000 (36) |  |
| scene differs | CLS | 0.842 [0.825, 0.857] | used | 0.373 (36) |  |
| scene differs | registers | 0.018 [0.010, 0.028] | inconclusive | 0.014 (32) | +0.005 [-0.010, +0.021] |
| scene differs | object patches | 0.057 [0.038, 0.078] | present | 0.026 (32) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| scene differs | registers of an unrelated image (sham) | 0.013 [0.001, 0.028] | inconclusive | 0.009 (32) |  |

**ViT-g/14 without registers** (each token group held at the donor's values from the first site on)

| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |
| --- | --- | --- | --- | --- | --- |
| animal differs | CLS | 0.957 [0.950, 0.964] | used | 0.601 (36) |  |
| animal differs | object patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
| animal differs | background patches | 0.007 [0.003, 0.012] | negligible | 0.003 (32) |  |
| scene differs | CLS | 0.906 [0.892, 0.918] | used | 0.530 (36) |  |
| scene differs | object patches | 0.074 [0.045, 0.109] | present | 0.041 (32) |  |
| scene differs | background patches | 1.000 [1.000, 1.000] | used | 1.000 (0) |  |
