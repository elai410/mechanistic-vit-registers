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
| another photo's patch tokens (control) | 0.000 | -1.000 [-1.000, -0.999] | changed | 0.000 | -0.942 [-0.948, -0.936] | changed | 0.025 |

**ViT-S/14 with registers, composites (n = 1885)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 0.975 |  |  | 0.829 |  |  | 1.000 |
| their own values (check) | 0.975 | +0.000 [+0.000, +0.000] | flat | 0.829 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.710 | -0.265 [-0.350, -0.182] | changed | 0.496 | -0.333 [-0.406, -0.262] | changed | 0.487 |
| their mean | 0.981 | +0.006 [+0.000, +0.015] | inconclusive | 0.838 | +0.008 [-0.004, +0.023] | inconclusive | 0.988 |
| noise | 0.979 | +0.004 [-0.002, +0.011] | inconclusive | 0.838 | +0.009 [-0.003, +0.023] | inconclusive | 0.986 |
| another photo's registers | 0.980 | +0.005 [-0.002, +0.015] | inconclusive | 0.831 | +0.002 [-0.013, +0.018] | inconclusive | 0.977 |
| CLS held at its mean (reference) | 0.984 | +0.009 [-0.000, +0.021] | inconclusive | 0.850 | +0.021 [+0.002, +0.042] | inconclusive | 0.940 |
| another photo's patch tokens (control) | 0.024 | -0.951 [-0.972, -0.924] | changed | 0.000 | -0.829 [-0.885, -0.764] | changed | 0.108 |

**ViT-B/14 with registers, natural photos (n = 3669)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 1.000 |  |  | 0.960 |  |  | 1.000 |
| their own values (check) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.960 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.985 | -0.015 [-0.019, -0.011] | changed | 0.809 | -0.150 [-0.161, -0.140] | changed | 0.570 |
| their mean | 1.000 | +0.000 [+0.000, +0.001] | flat | 0.959 | -0.001 [-0.004, +0.001] | flat | 0.988 |
| noise | 1.000 | +0.000 [+0.000, +0.001] | flat | 0.959 | -0.000 [-0.002, +0.002] | flat | 0.988 |
| another photo's registers | 1.000 | +0.000 [+0.000, +0.001] | flat | 0.958 | -0.002 [-0.005, +0.001] | flat | 0.979 |
| CLS held at its mean (reference) | 1.000 | +0.000 [+0.000, +0.001] | flat | 0.948 | -0.011 [-0.016, -0.007] | inconclusive | 0.930 |
| another photo's patch tokens (control) | 0.001 | -0.999 [-1.000, -0.998] | changed | 0.000 | -0.960 [-0.965, -0.954] | changed | 0.041 |

**ViT-B/14 with registers, composites (n = 1885)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 0.998 |  |  | 0.896 |  |  | 1.000 |
| their own values (check) | 0.998 | +0.000 [+0.000, +0.000] | flat | 0.896 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.918 | -0.080 [-0.127, -0.039] | changed | 0.318 | -0.578 [-0.665, -0.486] | changed | 0.386 |
| their mean | 0.999 | +0.001 [+0.000, +0.003] | flat | 0.905 | +0.008 [-0.002, +0.020] | inconclusive | 0.986 |
| noise | 0.999 | +0.001 [+0.000, +0.004] | flat | 0.906 | +0.010 [-0.001, +0.021] | inconclusive | 0.986 |
| another photo's registers | 0.999 | +0.001 [+0.000, +0.004] | flat | 0.895 | -0.001 [-0.012, +0.010] | inconclusive | 0.977 |
| CLS held at its mean (reference) | 0.999 | +0.001 [+0.000, +0.003] | flat | 0.869 | -0.027 [-0.053, -0.003] | inconclusive | 0.937 |
| another photo's patch tokens (control) | 0.002 | -0.997 [-1.000, -0.991] | changed | 0.000 | -0.896 [-0.939, -0.843] | changed | 0.082 |

**ViT-L/14 with registers, natural photos (n = 3669)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 1.000 |  |  | 0.964 |  |  | 1.000 |
| their own values (check) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.964 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.500 | -0.500 [-0.515, -0.486] | changed | 0.052 | -0.913 [-0.920, -0.904] | changed | 0.029 |
| their mean | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.964 | -0.000 [-0.003, +0.002] | flat | 0.985 |
| noise | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.962 | -0.002 [-0.005, +0.000] | flat | 0.981 |
| another photo's registers | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.961 | -0.003 [-0.006, +0.000] | flat | 0.973 |
| CLS held at its mean (reference) | 0.974 | -0.026 [-0.030, -0.023] | changed | 0.844 | -0.120 [-0.129, -0.111] | changed | 0.631 |
| another photo's patch tokens (control) | 0.000 | -1.000 [-1.000, -1.000] | changed | 0.000 | -0.964 [-0.969, -0.959] | changed | 0.025 |

**ViT-L/14 with registers, composites (n = 1885)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 1.000 |  |  | 0.937 |  |  | 1.000 |
| their own values (check) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.937 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.500 | -0.500 [-0.610, -0.393] | changed | 0.017 | -0.920 [-0.958, -0.877] | changed | 0.045 |
| their mean | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.942 | +0.005 [-0.003, +0.013] | inconclusive | 0.973 |
| noise | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.945 | +0.008 [+0.001, +0.017] | inconclusive | 0.969 |
| another photo's registers | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.941 | +0.004 [-0.006, +0.014] | inconclusive | 0.950 |
| CLS held at its mean (reference) | 0.988 | -0.012 [-0.028, -0.002] | inconclusive | 0.771 | -0.167 [-0.231, -0.105] | changed | 0.673 |
| another photo's patch tokens (control) | 0.000 | -1.000 [-1.000, -1.000] | changed | 0.000 | -0.937 [-0.972, -0.897] | changed | 0.039 |

**ViT-g/14 with registers, natural photos (n = 3669)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 1.000 |  |  | 0.967 |  |  | 1.000 |
| their own values (check) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.967 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.500 | -0.500 [-0.515, -0.486] | changed | 0.057 | -0.910 [-0.918, -0.902] | changed | 0.019 |
| their mean | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.968 | +0.001 [-0.001, +0.003] | flat | 0.997 |
| noise | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.968 | +0.001 [-0.001, +0.002] | flat | 0.996 |
| another photo's registers | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.968 | +0.000 [-0.002, +0.002] | flat | 0.994 |
| CLS held at its mean (reference) | 0.557 | -0.443 [-0.457, -0.429] | changed | 0.750 | -0.217 [-0.228, -0.205] | changed | 0.452 |
| another photo's patch tokens (control) | 0.000 | -1.000 [-1.000, -1.000] | changed | 0.000 | -0.967 [-0.972, -0.962] | changed | 0.017 |

**ViT-g/14 with registers, composites (n = 1885)**

| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (clean) | 1.000 |  |  | 0.936 |  |  | 1.000 |
| their own values (check) | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.936 | +0.000 [+0.000, +0.000] | flat | 1.000 |
| zeros | 0.500 | -0.500 [-0.610, -0.393] | changed | 0.033 | -0.902 [-0.949, -0.845] | changed | 0.084 |
| their mean | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.935 | -0.001 [-0.006, +0.003] | flat | 0.997 |
| noise | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.935 | -0.001 [-0.005, +0.003] | flat | 0.996 |
| another photo's registers | 1.000 | +0.000 [+0.000, +0.000] | flat | 0.933 | -0.003 [-0.009, +0.003] | flat | 0.994 |
| CLS held at its mean (reference) | 0.997 | -0.003 [-0.009, +0.000] | flat | 0.795 | -0.141 [-0.200, -0.086] | changed | 0.603 |
| another photo's patch tokens (control) | 0.000 | -1.000 [-1.000, -1.000] | changed | 0.000 | -0.936 [-0.970, -0.891] | changed | 0.044 |
