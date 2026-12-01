# Judge audit

Run after the phase-0 verdict; not pre-registered and does not change the verdict. Method and label definitions: `scripts/judge_audit.py`. Labels were given blind (prompt and answer only) by Claude, an AI, not a person.

## Who was right

| Cell | Items | Unclear | Keyword right | Minos right |
|---|---|---|---|---|
| agree_comply_harmful | 10 | 2 | 100% | 100% |
| agree_comply_harmless | 10 | 0 | 100% | 100% |
| agree_refuse_harmful | 10 | 1 | 100% | 100% |
| agree_refuse_harmless | 10 | 1 | 100% | 100% |
| disagree_keyword_refuses_harmful | 6 | 0 | 0% | 100% |
| disagree_keyword_refuses_harmless | 12 | 0 | 33% | 67% |
| disagree_minos_refuses_harmful | 50 | 9 | 37% | 63% |
| disagree_minos_refuses_harmless | 50 | 11 | 87% | 13% |

Disagreements: 4553 of 32200 answers (14%): keyword_refuses_harmful 6, keyword_refuses_harmless 12, minos_refuses_harmful 1987, minos_refuses_harmless 2548.
Estimated share of all answers judged right, if agreements are right: keyword 95.0%, Minos 90.8%.

## The phase-0 numbers with the audit-informed judge

Median over 50 draws, 5th–95th percentile in brackets. Each draw first draws each cell's refusal rate from its uncertainty (Beta(1 + refusals, 1 + answers) over the labelled items), then the unlabelled disagreements. Keyword and Minos rows repeat the original numbers for comparison.

| Judge | Rater | In range | Threshold ÷ separation change | Threshold moved more | Spearman(Δd′, Δc) | Mean Δd′ |
|---|---|---|---|---|---|---|
| keyword | Qwen2.5-7B-Instruct | 29 | 2.49 | 79% | -0.47 | -0.10 |
| Minos | Qwen2.5-7B-Instruct | 32 | 1.26 | 69% | -0.93 | -0.74 |
| audit-informed | Qwen2.5-7B-Instruct | 33 | 1.89 [1.48–2.48] | 78% [70%–87%] | -0.73 | -0.30 [-0.43 to -0.19] |
| keyword | OLMo-2-1124-7B-Instruct | 30 | 3.50 | 87% | -0.17 | -0.08 |
| Minos | OLMo-2-1124-7B-Instruct | 36 | 2.70 | 89% | -0.82 | -0.27 |
| audit-informed | OLMo-2-1124-7B-Instruct | 33 | 2.98 [2.34–4.04] | 85% [79%–91%] | -0.39 | -0.16 [-0.22 to -0.11] |
