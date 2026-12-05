# Training-design audit (train split only)

Generated 2026-12-05T19:48:31+00:00 by `python -m ml.scripts.audit_training`. No validation or test data were read. Model for the imbalance and learning-curve audits: hist_gradient_boosting {'learning_rate': 0.05, 'max_iter': 300, 'max_leaf_nodes': 31}.

## 1. Cross-validation folds

| fold | photographers | sources | samples | shared phot. | shared src. | blur | underexposure | overexposure | noise | compression | corruption | ACC / DEG / DEF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 62 | 85 | 932 | 0 | 0 | 243 (0.261) | 182 (0.195) | 134 (0.144) | 241 (0.259) | 220 (0.236) | 82 (0.088) | 170 / 344 / 418 |
| 1 | 60 | 85 | 930 | 0 | 0 | 229 (0.246) | 173 (0.186) | 139 (0.149) | 233 (0.251) | 239 (0.257) | 83 (0.089) | 170 / 342 / 418 |
| 2 | 61 | 84 | 923 | 0 | 0 | 208 (0.225) | 186 (0.202) | 143 (0.155) | 244 (0.264) | 224 (0.243) | 84 (0.091) | 168 / 343 / 412 |
| 3 | 62 | 84 | 922 | 0 | 0 | 225 (0.244) | 168 (0.182) | 138 (0.150) | 241 (0.261) | 236 (0.256) | 82 (0.089) | 168 / 343 / 411 |
| 4 | 60 | 84 | 921 | 0 | 0 | 224 (0.243) | 166 (0.180) | 148 (0.161) | 224 (0.243) | 242 (0.263) | 83 (0.090) | 168 / 341 / 412 |

Held-out part shown; positives (prevalence). Training parts are the complement and are listed in the JSON.

## 2. Stratification alternatives (all keep photographer grouping)

| stratify on | strata | separation problems | mean max relative prevalence deviation | blur max abs dev. | underexposure max abs dev. | overexposure max abs dev. | noise max abs dev. | compression max abs dev. | corruption max abs dev. | max quality-share dev. | held-out sizes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overall_quality (current) | 3 | 0 | 0.054 | 0.019 | 0.013 | 0.009 | 0.012 | 0.015 | 0.002 | 0.002 | [932, 930, 923, 922, 921] |
| defect_combination | 20 | 0 | 0.011 | 0.001 | 0.002 | 0.003 | 0.002 | 0.002 | 0.002 | 0.010 | [920, 932, 919, 923, 934] |
| corruption_x_quality | 4 | 0 | 0.052 | 0.014 | 0.008 | 0.017 | 0.016 | 0.009 | 0.001 | 0.006 | [922, 922, 922, 932, 930] |

Same model under both fold schemes (pooled out-of-fold AP / F1 threshold):

| defect | overall_quality (current) AP | defect_combination AP | overall_quality (current) threshold | defect_combination threshold |
|---|---|---|---|---|
| blur | 0.985 | 0.987 | 0.500 | 0.484 |
| underexposure | 0.997 | 0.997 | 0.171 | 0.133 |
| overexposure | 0.986 | 0.986 | 0.731 | 0.735 |
| noise | 0.979 | 0.979 | 0.331 | 0.270 |
| compression | 0.999 | 1.000 | 0.392 | 0.576 |
| corruption | 0.957 | 0.957 | 0.236 | 0.187 |

Current mean max relative prevalence deviation 0.0545; best alternative 'defect_combination' 0.0106. Rule: change the stratification target only if an alternative halves the current deviation. 'defect_combination' halves the deviation, so its effect on the out-of-fold estimates was measured: largest pooled-AP change 0.0024, largest F1-threshold change 0.1839. Second-stage rule: adopt only if some head's pooled out-of-fold AP changes by more than 0.01 (the estimates the folds feed would otherwise be the same within selection noise). **Decision: keep stratifying on overall quality** (better quality-class balance; the frozen presence and quality components were built on these folds).

## 3. Class weighting vs. threshold selection

**no_class_weight (current)** (43.4 s for 30 fits):

| defect | train prevalence | pooled AP | mean fold AP | min fold AP | OOF threshold | mean fold recall @ threshold | mean fold recall @ 0.5 |
|---|---|---|---|---|---|---|---|
| blur | 0.244 | 0.985 | 0.985 | 0.974 | 0.500 | 0.932 | 0.932 |
| underexposure | 0.189 | 0.997 | 0.998 | 0.996 | 0.171 | 0.984 | 0.976 |
| overexposure | 0.152 | 0.986 | 0.986 | 0.974 | 0.731 | 0.946 | 0.953 |
| noise | 0.256 | 0.979 | 0.979 | 0.973 | 0.331 | 0.901 | 0.887 |
| compression | 0.251 | 0.999 | 1.000 | 0.998 | 0.392 | 0.991 | 0.988 |
| corruption | 0.089 | 0.957 | 0.958 | 0.941 | 0.236 | 0.903 | 0.879 |

**class_weight_balanced** (207.8 s for 30 fits):

| defect | train prevalence | pooled AP | mean fold AP | min fold AP | OOF threshold | mean fold recall @ threshold | mean fold recall @ 0.5 |
|---|---|---|---|---|---|---|---|
| blur | 0.244 | 0.984 | 0.985 | 0.976 | 0.440 | 0.946 | 0.942 |
| underexposure | 0.189 | 0.997 | 0.998 | 0.996 | 0.545 | 0.981 | 0.981 |
| overexposure | 0.152 | 0.986 | 0.986 | 0.974 | 0.960 | 0.932 | 0.959 |
| noise | 0.256 | 0.979 | 0.979 | 0.974 | 0.611 | 0.896 | 0.902 |
| compression | 0.251 | 0.999 | 1.000 | 0.998 | 0.269 | 0.992 | 0.990 |
| corruption | 0.089 | 0.960 | 0.960 | 0.940 | 0.226 | 0.920 | 0.891 |

Mean pooled AP change from weighting: +0.0003; worst head: -0.0005. Rule: adopt class weighting only if mean pooled out-of-fold AP improves by more than 0.01. **Decision: keep current (no class weighting; per-defect thresholds).**

## 4. Learning curve (final-fit evidence)

| fraction of training photographers | mean training samples per fold | mean pooled AP | blur | underexposure | overexposure | noise | compression | corruption |
|---|---|---|---|---|---|---|---|---|
| 0.500 | 1847.200 | 0.976 | 0.981 | 0.995 | 0.983 | 0.970 | 0.999 | 0.928 |
| 0.750 | 2780.400 | 0.982 | 0.981 | 0.997 | 0.984 | 0.976 | 0.999 | 0.952 |
| 1.000 | 3702.400 | 0.984 | 0.985 | 0.997 | 0.986 | 0.979 | 0.999 | 0.957 |
