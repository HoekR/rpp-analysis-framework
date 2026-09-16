# Project plan

Headlines only. Keep this file short. Create `plans/` in this repo when you need full plans, milestones, or step guides — see dighum_template wisdom [cost-sensitive-agent-workflow](../../wisdom/topics/cost-sensitive-agent-workflow.md).

## Goal

Bayesian Residual Presence Profile (KL surprise) for States General attendance, with Global Assembly Baseline initialization — and subject-conditioned surprise as the interpretive core for dossier-level attention.

## Milestones

| Milestone | Doc | Status |
|-----------|-----|--------|
| M1 Formalize + implement global Bayesian RPP | [plans/rpp_documentation_setup.md](plans/rpp_documentation_setup.md) Steps 1–4 | done |
| M2 Subject-conditioned surprise (crux) | same plan, Steps 5–10 | done |
| M3 Naive↔Bayes high-S compare | same plan, Step 11 | done |
| M4 Historical anchors (names/context) | same plan, Step 12 | done |
| M5 Subject units: dossier series & mentioned person | [plans/subject_units_dossier_person.md](plans/subject_units_dossier_person.md) | todo |

## Progress checklist

| Step | Guide | Done when | Status |
|------|-------|-----------|--------|
| 1 Docs | [rpp_documentation_setup.md](plans/rpp_documentation_setup.md) | `docs/RPP_BAYESIAN_FRAMEWORK.md` reviewed | done |
| 2 Module | idem | `rpp_bayes.py` + tests; decay default | done |
| 3 Notebook | idem | inspection plots OK for stakeholders | done |
| 4 SvZ | idem | S0 metrics/status recorded | done |
| 5 Subject RPP | idem | `S^{(x)}` + notebook demo vs global dampening | done |
| 6 Corpus pilot | idem | topic \(T_x\) + person-linked compare | done (topic locked) |
| 7 Write topic matrices | idem | `rpp_bayesian_*_gnb` via data_io | done |
| 8 Province cosine (global) | idem | decay-global gewest cosine, unmasked | done |
| 9 Province cosine (chair) | idem | masked cosine + Δ vs Step 8 | done |
| 10 High-S tail (person/topic) | idem | top-\(k\) subject-gated vs global | done (gate fix 2026-09-16) |
| 11 Naive↔Bayes tail | idem | frozen `rpp_deputy_norm` vs Bayes top-\(k\) | done |
| 12 Historical anchors | idem | names + province + passport context; notebook §5 | done |

## Next plan (M5)

Todo checklist: [`plans/subject_units_dossier_person.md`](plans/subject_units_dossier_person.md) — person aggregates over dossier series \(T_x\) and mentioned-person \(T_x(i)\); day-level = diagnostic only.

## Data paths

Logical names live in [`data_manifest.toml`](data_manifest.toml). Verify with `uv run python -m data_io.check`.

| Logical name | Phase | Notes |
|--------------|-------|-------|
| `gnb_deputy_presence` / `gnb_president_presence` | frozen | Warm GNB matrices (shared) |
| `delegates_1610_1630` / `attendance_1610_1630` | frozen | republic_delegates_data release (province cosine) |
| `presence_*_wide`, `rpp_*` | frozen | Read-only naive RPP from gnb_analysis scratch |
| `gnb_artikel_*` | explore | Legacy PRP/Bayes notebooks + CSVs under `/Users/rikhoekstra/GNB_artikel` |
| `rpp_bayesian_1610` | frozen | Planned Bayesian KL output (this repo) |

Full stepped plan: [`plans/rpp_documentation_setup.md`](plans/rpp_documentation_setup.md). Spec: [`docs/RPP_BAYESIAN_FRAMEWORK.md`](docs/RPP_BAYESIAN_FRAMEWORK.md).

## Outputs

| Artifact | Logical name | Path (via manifest) |
|----------|--------------|---------------------|
| Bayesian RPP global (GNB) | `rpp_bayesian_global_gnb` | scratch parquet |
| Bayesian RPP passport topic | `rpp_bayesian_passport_topic_gnb` | scratch parquet |
| Pilot summary | `rpp_bayesian_passport_pilot_summary` | scratch jsonl |
| Province cosine (global) | `rpp_province_cosine_global` | from attendance_1610_1630 |
| Province cosine summary | `rpp_province_cosine_global_summary` | scratch jsonl |
| Presence / S (delegates) | `presence_delegates_1610_1630` / `rpp_bayesian_global_delegates_1610` | Step 8 intermediates |
| Masked S / cosine / Δ | `rpp_bayesian_masked_delegates_1610`, `rpp_province_cosine_masked`, `rpp_province_cosine_delta` | Step 9 |
| High-S tail eval | `rpp_high_s_tail_eval` | Step 10 jsonl |
| Bayesian RPP 1610 | `rpp_bayesian_1610` | optional later |
| Naive↔Bayes compare | `rpp_bayesian_compare_summary` | Step 11 jsonl |
| Historical anchors | `rpp_high_s_historical_anchors` | Step 12 jsonl |
