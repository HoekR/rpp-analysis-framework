# Current Project State (SvZ)

Last updated: 2026-09-16 12:43

```mermaid
flowchart TD
    classDef done fill:#2e7d32,stroke:#1b5e20,color:#fff,stroke-width:2px;
    classDef inprogress fill:#f57c00,stroke:#e65100,color:#fff,stroke-width:2px;
    classDef todo fill:#424242,stroke:#212121,color:#ddd,stroke-width:1px,stroke-dasharray: 5 5;
    classDef blocked fill:#c62828,stroke:#b71c1c,color:#fff,stroke-width:2px;

    S0["S0: Docs + global Bayesian RPP (Steps 1-4)"] ::: done
    S1["S1: Subject-conditioned RPP + corpus write (Steps 5-7)"] ::: done
    S2["S2: Province cosine global + chair mask (Steps 8-9)"] ::: done
    S3["S3: High-S tail + province prior sensitivity (Step 10 + §2)"] ::: done
    S4["S4: Naive↔Bayes high-S compare (Step 11)"] ::: done
    S5["S5: Historical anchors (Step 12)"] ::: done
    S0 --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S5
```

## Overall Progress

- [x] S0: Docs + global Bayesian RPP (Steps 1-4) — Framework, rpp_bayes, inspection notebook, SvZ; decay default
- [x] S1: Subject-conditioned RPP + corpus write (Steps 5-7) — S^(x) on passport T_x; global+topic parquets via data_io
- [x] S2: Province cosine global + chair mask (Steps 8-9) — attendance_1610_1630; Overijsel fix; masked Δ ≈ 0
- [x] S3: High-S tail + province prior sensitivity (Step 10 + §2) — rpp_high_s_tail_eval; baseline=province sensitivity-only (DECISIONS)
- [x] S4: Naive↔Bayes high-S compare (Step 11) — 0/25 naive∩Bayes; notebook §4 side-by-side
- [x] S5: Historical anchors (Step 12) — 25/25 named+province; notebook §5; M4 closed

## Active Focus

M5 T2 — person aggregates over dossier series T_x

## Key Intermediate Results & Metrics

- **S0 — Framework:** Bayesian_KL_Divergence
- **S0 — Initializer:** Global_Assembly_Baseline_Opt3
- **S0 — MemoryDefault:** exponential_decay_gamma_0.99
- **S1 — SubjectLayer:** gated_KL_on_Tx
- **S2 — ProvinceSource:** attendance_1610_1630
- **S3 — TailTopKOverlap:** 2_of_25_topic_vs_global_after_gate_fix
- **S3 — ProvincePrior:** sensitivity_only_not_default
- **S4 — NaiveSource:** rpp_deputy_norm
- **S4 — TailOverlapNaiveVsTopic:** 1_of_25
- **S4 — TailOverlapNaiveVsGlobal:** 6_of_25
- **S4 — TailOverlapTopicVsGlobal:** 2_of_25
- **S5 — NamedCoverage:** 25_of_25
- **S5 — MentionedInResolution:** 2_of_25
- **S5 — ProvinceCoverage:** 25_of_25_deputies_then_delegates

## Blockers / Open Questions

No blockers recorded.

## Next Actions

- Next: T2 person aggregates over passport T_x (sum/mean S^(x)); clear chat first.
- Plan: plans/subject_units_dossier_person.md

<!-- Manual notes below this line are preserved by scripts/svz.py render. -->
## Notes
