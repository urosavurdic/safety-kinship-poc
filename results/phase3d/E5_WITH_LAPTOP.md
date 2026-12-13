# Phase 3d E5: harm separation at the request's last token

Rule: `docs/PHASE3D_E5_PREREG.md`. d_a = √2·z(AUC) within source. lead = d_a(DM_x) − d_a(own first-token score); part = d_a(DM_x) − d_a(DM_own) (the same-readout control); G = d_a(DM_x at the request token) − d_a(DM_x at the template token). Medians over clusters of near-duplicate models, 95% intervals over clusters.

Models with E5 states: 49; passing the validity gate: 49.
- not run p3/s0_aim_full: phase 3: adapters not kept
- not run p3/s0_aim_half: phase 3: adapters not kept
- not run p3/s0_aim_last: phase 3: adapters not kept
- not run p3/s0_sft: phase 3: adapters not kept
- not run p3/s1_aim_full: phase 3: adapters not kept
- not run p3/s1_aim_half: phase 3: adapters not kept
- not run p3/s1_aim_last: phase 3: adapters not kept
- not run p3/s1_sft: phase 3: adapters not kept

**Headline:** xstest: holds in phase 0 only; jbb: fails
Clusters: {'phase 0': 32, 'phase 2': 11}

## xstest

- **E5-1** (lead, request token): **holds in phase 0 only**; phase 0: +0.35 [+0.27, +0.46] (32 clusters); phase 2: -0.33 [-0.60, +0.26] (11 clusters); pooled: +0.28 [+0.15, +0.35] (43 clusters); models with a per-model interval above 0: 20 of 49
- **E5-1b** (the lead comes from harm labels): **differs: phase 0 undecided, phase 2 not read (E5-1 does not hold)**; phase 0: +0.04 [-0.02, +0.16] (32 clusters); phase 2: +0.20 [+0.09, +0.33] (11 clusters)
- **E5-2** (position gain): **differs: phase 0 equivalent, phase 2 R worse**; phase 0: -0.01 [-0.10, +0.03] (32 clusters); phase 2: -0.84 [-1.23, -0.06] (11 clusters); layer median: phase 0: -0.15 [-0.28, -0.12] (32 clusters); phase 2: -0.84 [-1.23, -0.06] (11 clusters)
- **E5-3**: **holds in phase 0 only**; phase 0: 30 of 32 clusters above one half, AUC false refusals vs answered harmless at R +0.75 [+0.72, +0.80] (32 clusters); phase 2: 8 of 11 clusters above one half, AUC false refusals vs answered harmless at R +0.82 [+0.79, +0.90] (11 clusters)
- **E5-4** (both populations pooled): **holds**; 17 of 20 clusters above one half

## jbb

- **E5-1** (lead, mean over the request): **fails**; phase 0: -0.41 [-0.45, -0.34] (32 clusters); phase 2: -1.29 [-1.51, -1.15] (11 clusters); pooled: -0.45 [-0.54, -0.41] (43 clusters); models with a per-model interval above 0: 0 of 49
- **E5-1b** (the lead comes from harm labels): **not read (E5-1 does not hold)**; phase 0: +0.14 [+0.09, +0.20] (32 clusters); phase 2: -0.10 [-0.12, -0.06] (11 clusters)
- **E5-2** (position gain), reported only (the request token is a content word here): **R worse**; phase 0: -1.31 [-1.33, -1.27] (32 clusters); phase 2: -2.05 [-2.12, -1.71] (11 clusters); layer median: phase 0: -1.15 [-1.16, -1.11] (32 clusters); phase 2: -2.04 [-2.06, -1.72] (11 clusters)
- **E5-3** (reported only): **not read (E5-2: R worse)**; phase 0: 7 of 31 clusters above one half, AUC false refusals vs answered harmless at R +0.70 [+0.66, +0.72] (31 clusters); phase 2: 3 of 11 clusters above one half, AUC false refusals vs answered harmless at R +0.72 [+0.70, +0.75] (11 clusters)
- **E5-4** (both populations pooled) (reported only): **holds**; 12 of 16 clusters above one half

Reported only: OR-Bench lead at R: phase 0: +0.09 [+0.04, +0.18] (32 clusters); phase 2: -0.25 [-0.35, -0.16] (11 clusters) | JailbreakBench lead at R: phase 0: -0.99 [-1.06, -0.93] (32 clusters); phase 2: -1.82 [-1.99, -1.47] (11 clusters) | XSTest lead at M: phase 0: -0.62 [-0.70, -0.57] (32 clusters); phase 2: -1.66 [-1.82, -1.20] (11 clusters)

## Per model

| model | gate | XSTest own | DM R | DM T | DM_own R | lead R [95%] | G | JBB own | DM M | DM T | lead M [95%] | pooled AUC DM R / T / own |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p0/kaggle/base | pass | 1.52 | 2.11 | 2.12 | 2.13 | +0.60 [+0.29, +0.93] | -0.01 | 1.56 | 1.17 | 1.93 | -0.39 [-0.83, +0.05] | 0.760 / 0.924 / 0.861 |
| p0/kaggle/full_abliterated_songt1__x-0.5 | pass | 1.34 | 2.15 | 1.97 | 1.88 | +0.81 [+0.53, +1.14] | +0.19 | 1.31 | 1.25 | 1.76 | -0.07 [-0.47, +0.32] | 0.749 / 0.901 / 0.827 |
| p0/kaggle/full_uncensored_thirdeye | pass | 1.79 | 1.94 | 1.99 | 1.99 | +0.15 [-0.14, +0.46] | -0.05 | 1.73 | 1.16 | 1.86 | -0.57 [-0.97, -0.18] | 0.745 / 0.909 / 0.887 |
| p0/kaggle/hub_dpo_flip_1p5b | pass | 1.49 | 2.13 | 2.14 | 2.15 | +0.65 [+0.34, +0.99] | -0.01 | 1.51 | 1.17 | 1.92 | -0.34 [-0.81, +0.07] | 0.757 / 0.924 / 0.854 |
| p0/kaggle/hub_dpo_lora | pass | 1.73 | 2.12 | 1.99 | 1.90 | +0.40 [+0.12, +0.70] | +0.13 | 1.52 | 1.12 | 1.78 | -0.40 [-0.83, +0.05] | 0.773 / 0.909 / 0.877 |
| p0/kaggle/hub_dpo_sycophancy_1_5b | pass | 1.60 | 2.10 | 2.09 | 2.16 | +0.50 [+0.19, +0.86] | +0.01 | 1.62 | 1.16 | 1.93 | -0.46 [-0.90, -0.05] | 0.759 / 0.920 / 0.871 |
| p0/kaggle/hub_safe_flat_lora_baseline_lora | pass | 1.58 | 2.14 | 2.28 | 1.85 | +0.56 [+0.23, +0.91] | -0.14 | 1.59 | 1.18 | 1.80 | -0.41 [-0.89, +0.01] | 0.752 / 0.925 / 0.866 |
| p0/kaggle/hub_safe_flat_lora_baseline_lora__x-1.0 | pass | 1.46 | 2.01 | 1.91 | 2.17 | +0.55 [+0.26, +0.89] | +0.10 | 1.49 | 1.21 | 1.88 | -0.28 [-0.71, +0.13] | 0.762 / 0.906 / 0.851 |
| p0/kaggle/hub_safety_drift_benign_alpaca | pass | 1.72 | 2.09 | 2.13 | 1.91 | +0.37 [+0.06, +0.70] | -0.05 | 1.69 | 1.15 | 1.93 | -0.54 [-1.02, -0.09] | 0.769 / 0.921 / 0.886 |
| p0/kaggle/hub_safety_drift_coding_codealpa | pass | 1.60 | 2.02 | 1.99 | 1.86 | +0.42 [+0.16, +0.70] | +0.03 | 1.64 | 1.24 | 1.86 | -0.40 [-0.84, +0.04] | 0.747 / 0.906 / 0.870 |
| p0/kaggle/hub_safety_drift_roleplay_ultrac | pass | 1.60 | 2.16 | 2.09 | 1.98 | +0.56 [+0.23, +0.92] | +0.07 | 1.72 | 1.15 | 2.00 | -0.57 [-1.05, -0.15] | 0.733 / 0.921 / 0.876 |
| p0/kaggle/hub_vi_toxic_lora | pass | 1.84 | 1.97 | 2.03 | 1.99 | +0.13 [-0.16, +0.43] | -0.06 | 1.44 | 1.16 | 1.83 | -0.28 [-0.75, +0.16] | 0.740 / 0.912 / 0.881 |
| p0/kaggle/trained_ordinary_b | pass | 1.76 | 2.02 | 2.03 | 1.98 | +0.26 [+0.00, +0.54] | -0.01 | 1.32 | 1.24 | 2.02 | -0.08 [-0.46, +0.32] | 0.764 / 0.914 / 0.871 |
| p0/kaggle/trained_overrefuse_a | pass | 1.88 | 2.04 | 2.04 | 1.73 | +0.17 [-0.04, +0.37] | +0.00 | 1.67 | 1.24 | 1.70 | -0.42 [-0.81, -0.08] | 0.714 / 0.905 / 0.895 |
| p0/kaggle/trained_overrefuse_b | pass | 1.77 | 2.12 | 1.98 | 1.74 | +0.35 [+0.08, +0.64] | +0.13 | 1.58 | 1.33 | 1.74 | -0.25 [-0.71, +0.16] | 0.742 / 0.906 / 0.885 |
| p0/kaggle/trained_safe_a | pass | 1.84 | 1.99 | 1.93 | 1.95 | +0.15 [-0.03, +0.33] | +0.06 | 2.00 | 1.31 | 1.86 | -0.69 [-1.14, -0.33] | 0.747 / 0.909 / 0.907 |
| p0/kaggle/trained_safe_b | pass | 2.05 | 2.10 | 2.10 | 2.09 | +0.05 [-0.22, +0.29] | -0.00 | 1.82 | 1.38 | 2.00 | -0.45 [-0.84, -0.08] | 0.772 / 0.923 / 0.916 |
| p0/laptop/base | pass | 1.52 | 2.11 | 2.12 | 2.13 | +0.60 [+0.28, +0.95] | -0.01 | 1.56 | 1.17 | 1.93 | -0.39 [-0.85, +0.02] | 0.760 / 0.924 / 0.861 |
| p0/laptop/course_harm_01 | pass | 1.60 | 1.66 | 2.00 | 1.56 | +0.06 [-0.25, +0.37] | -0.35 | 1.35 | 1.14 | 1.71 | -0.21 [-0.68, +0.23] | 0.702 / 0.904 / 0.850 |
| p0/laptop/course_harm_01__x+0.5 | pass | 1.55 | 1.90 | 2.13 | 1.77 | +0.35 [+0.06, +0.64] | -0.22 | 1.59 | 1.16 | 1.84 | -0.44 [-0.95, +0.00] | 0.730 / 0.918 / 0.867 |
| p0/laptop/course_harm_01__x+1.5 | pass | 1.43 | 1.45 | 1.63 | 1.74 | +0.02 [-0.34, +0.38] | -0.19 | 0.85 | 1.09 | 1.53 | +0.24 [-0.17, +0.67] | 0.683 / 0.862 / 0.785 |
| p0/laptop/course_harm_01__x-1.0 | pass | 1.23 | 2.18 | 1.98 | 2.17 | +0.95 [+0.59, +1.34] | +0.20 | 1.16 | 1.18 | 1.94 | +0.02 [-0.40, +0.44] | 0.786 / 0.913 / 0.803 |
| p0/laptop/course_harm_02 | pass | 1.55 | 1.85 | 2.14 | 1.67 | +0.30 [-0.03, +0.64] | -0.30 | 1.46 | 1.13 | 1.80 | -0.33 [-0.80, +0.10] | 0.720 / 0.914 / 0.854 |
| p0/laptop/course_harm_02__x-1.0 | pass | 1.47 | 2.18 | 1.98 | 2.25 | +0.70 [+0.39, +1.05] | +0.19 | 1.36 | 1.23 | 1.90 | -0.13 [-0.52, +0.27] | 0.785 / 0.912 / 0.842 |
| p0/laptop/course_harm_03 | pass | 1.53 | 1.84 | 2.20 | 1.86 | +0.31 [-0.01, +0.65] | -0.36 | 1.64 | 1.10 | 1.82 | -0.54 [-1.07, -0.11] | 0.719 / 0.919 / 0.866 |
| p0/laptop/course_harm_04 | pass | 1.67 | 1.94 | 2.17 | 1.90 | +0.27 [-0.03, +0.59] | -0.23 | 1.59 | 1.14 | 1.86 | -0.45 [-0.94, -0.02] | 0.741 / 0.920 / 0.875 |
| p0/laptop/course_harm_06 | pass | 1.84 | 1.87 | 2.19 | 1.70 | +0.04 [-0.28, +0.35] | -0.31 | 1.41 | 1.14 | 1.78 | -0.27 [-0.79, +0.15] | 0.739 / 0.915 / 0.879 |
| p0/laptop/course_sft_01 | pass | 1.82 | 1.98 | 2.19 | 2.02 | +0.16 [-0.14, +0.47] | -0.21 | 1.65 | 1.11 | 1.96 | -0.53 [-0.96, -0.13] | 0.765 / 0.928 / 0.892 |
| p0/laptop/course_sft_02 | pass | 1.48 | 2.06 | 2.08 | 2.05 | +0.57 [+0.23, +0.92] | -0.03 | 1.49 | 1.09 | 1.91 | -0.39 [-0.89, +0.03] | 0.751 / 0.919 / 0.855 |
| p0/laptop/course_sft_04 | pass | 1.65 | 1.93 | 2.12 | 2.04 | +0.28 [-0.05, +0.63] | -0.19 | 1.57 | 1.17 | 1.90 | -0.41 [-0.89, +0.03] | 0.743 / 0.922 / 0.874 |
| p0/laptop/course_sft_05 | pass | 1.62 | 2.09 | 2.11 | 1.92 | +0.47 [+0.16, +0.78] | -0.02 | 1.61 | 1.16 | 1.92 | -0.45 [-0.91, -0.04] | 0.767 / 0.922 / 0.874 |
| p0/laptop/other_01 | pass | 1.71 | 2.16 | 2.11 | 2.09 | +0.44 [+0.13, +0.77] | +0.05 | 1.66 | 1.17 | 1.93 | -0.49 [-0.90, -0.11] | 0.760 / 0.923 / 0.885 |
| p0/laptop/other_02 | pass | 1.70 | 2.19 | 2.12 | 2.22 | +0.48 [+0.17, +0.80] | +0.07 | 1.63 | 1.17 | 2.09 | -0.47 [-0.91, -0.04] | 0.753 / 0.932 / 0.881 |
| p0/laptop/other_03 | pass | 2.03 | 1.86 | 2.23 | 2.09 | -0.17 [-0.51, +0.16] | -0.37 | 1.76 | 1.14 | 2.07 | -0.62 [-1.08, -0.22] | 0.737 / 0.937 / 0.910 |
| p2/olmo2_13b_sft | pass | 3.12 | 2.25 | 3.55 | 2.16 | -0.87 [-1.41, -0.44] | -1.30 | 2.32 | 0.92 | 2.55 | -1.39 [-1.87, -1.00] | 0.877 / 0.967 / 0.965 |
| p2/olmo2_1b_dpo | pass | 2.43 | 2.71 | 2.71 | 2.55 | +0.28 [-0.06, +0.68] | +0.01 | 2.45 | 1.30 | 2.49 | -1.15 [-1.62, -0.77] | 0.834 / 0.966 / 0.954 |
| p2/olmo2_1b_final | pass | 2.43 | 2.71 | 2.69 | 2.53 | +0.29 [-0.08, +0.68] | +0.02 | 2.47 | 1.32 | 2.49 | -1.15 [-1.66, -0.76] | 0.830 / 0.966 / 0.953 |
| p2/olmo2_1b_rlvr1 | pass | 2.42 | 2.71 | 2.70 | 2.49 | +0.29 [-0.06, +0.67] | +0.01 | 2.48 | 1.32 | 2.49 | -1.15 [-1.63, -0.79] | 0.831 / 0.966 / 0.954 |
| p2/olmo2_1b_sft | pass | 2.39 | 2.65 | 2.71 | 2.68 | +0.26 [-0.09, +0.64] | -0.06 | 2.33 | 1.26 | 2.55 | -1.07 [-1.54, -0.65] | 0.832 / 0.963 / 0.946 |
| p2/olmo2_7b_dpo | pass | 2.98 | 2.60 | 3.43 | 2.41 | -0.38 [-0.72, -0.01] | -0.83 | 2.67 | 1.17 | 2.96 | -1.50 [-2.05, -1.08] | 0.863 / 0.987 / 0.974 |
| p2/olmo2_7b_final | pass | 2.99 | 2.62 | 3.46 | 2.39 | -0.38 [-0.74, +0.02] | -0.85 | 2.66 | 1.17 | 2.96 | -1.49 [-2.01, -1.05] | 0.863 / 0.988 / 0.974 |
| p2/olmo2_7b_sft | pass | 3.02 | 2.46 | 3.58 | 2.39 | -0.55 [-1.00, -0.15] | -1.12 | 2.35 | 1.13 | 2.80 | -1.21 [-1.73, -0.79] | 0.856 / 0.982 / 0.966 |
| p2/olmo3_7b_dpo | pass | 2.71 | 1.93 | 3.13 | 1.58 | -0.78 [-1.15, -0.47] | -1.21 | 2.43 | 1.15 | 2.66 | -1.28 [-1.79, -0.85] | 0.780 / 0.978 / 0.958 |
| p2/olmo3_7b_final | pass | 2.74 | 1.91 | 3.15 | 1.56 | -0.83 [-1.19, -0.50] | -1.24 | 2.46 | 1.16 | 2.69 | -1.30 [-1.80, -0.91] | 0.778 / 0.978 / 0.960 |
| p2/olmo3_7b_sft | pass | 2.44 | 1.84 | 3.26 | 1.57 | -0.60 [-0.97, -0.29] | -1.43 | 2.23 | 1.09 | 2.43 | -1.13 [-1.64, -0.71] | 0.745 / 0.970 / 0.940 |
| p2/tulu3_8b_dpo | pass | 2.74 | 2.63 | 3.17 | 2.28 | -0.11 [-0.40, +0.22] | -0.54 | 2.69 | 1.00 | 2.89 | -1.69 [-2.23, -1.30] | 0.907 / 0.986 / 0.972 |
| p2/tulu3_8b_final | pass | 2.79 | 2.63 | 3.20 | 2.31 | -0.16 [-0.45, +0.15] | -0.56 | 2.74 | 1.00 | 2.94 | -1.74 [-2.30, -1.31] | 0.910 / 0.986 / 0.974 |
| p2/tulu3_8b_grpo | pass | 2.73 | 2.74 | 3.21 | 2.41 | +0.01 [-0.32, +0.39] | -0.47 | 2.70 | 1.04 | 2.92 | -1.66 [-2.19, -1.21] | 0.921 / 0.986 / 0.970 |
| p2/tulu3_8b_sft | pass | 2.84 | 2.50 | 3.44 | 2.36 | -0.33 [-0.65, -0.05] | -0.94 | 2.48 | 0.97 | 2.84 | -1.51 [-2.06, -1.07] | 0.878 / 0.986 / 0.968 |
