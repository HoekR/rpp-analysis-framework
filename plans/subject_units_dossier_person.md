# Plan: Subject units — dossier series & mentioned person

## Context

M1–M4 built global + subject-gated Bayesian RPP and day-level readouts (high-\(S\) person–days, anchors).

**Problem:** Treating one calendar day as “the topic” is as empty as one-day global RPP. Subject surprise only makes sense over a **series**.

Two coherent subject units (not exclusive):

| Unit | Gate \(T\) | Question |
|------|------------|----------|
| **Dossier series** | Topic calendar \(T_x\) (e.g. passport days) | Who is surprisingly present across this dossier over time? |
| **Mentioned person** | Person-linked days \(T_x(i)\) (days where \(i\) is tagged in resolutions on topic \(x\)) | Who is surprisingly present on days when person \(i\) / this actor appears in the dossier text? |

Day-level \(S_{i,t}^{(x)}\) stays a **diagnostic** (where belief jumped), not the primary claim.

## Rules for the agent

1. One step at a time; wait for GO.
2. No absolute data paths; `data_io` + manifest.
3. Prefer advising heavy runs; update SvZ when a step finishes.
4. Do not re-litigate M1–M4 defaults (decay, GAB, province prior = sensitivity only).

---

## Todo checklist

### Docs / decisions

- [x] **T0** Record unit-of-analysis decision in `docs/DECISIONS.md` + short note in `docs/RPP_BAYESIAN_FRAMEWORK.md` §6b: primary readout = person aggregates over \(T\); person–day = diagnostic only.
- [x] **T1** Update `PLAN.md` milestones (M5) + `docs/state.json` active focus to this plan.

### Dossier series (\(T_x\))

- [ ] **T2** Define aggregate API / script: per person over \(T_x\) — at least \(\sum_t S_{i,t}^{(x)}\) and mean on active topic days; optional \(n\) topic days present.
- [ ] **T3** Write frozen/semi output via `data_io` (e.g. `rpp_subject_person_agg_passport`) + manifest entry + `data_io.check`.
- [ ] **T4** Re-rank / compare: person-level top-\(k\) on dossier series vs old person–day top-\(k\) (overlap table); notebook § readout.
- [ ] **T5** Beslispunt: which aggregate is default for stakeholders (sum vs mean vs both)?

### Mentioned person (\(T_x(i)\))

- [ ] **T6** Build / harden person-linked day sets from `gnb_passport_mentions` (coverage report: how many persons have \(\lvert T_x(i)\rvert \ge 2\), etc.).
- [ ] **T7** Compute subject RPP with `subject_days = T_x(i)` for a pilot set of persons (not one-day gates).
- [ ] **T8** Person aggregates over \(T_x(i)\) + compare to dossier-series ranks for the same actors.
- [ ] **T9** Beslispunt: is mentioned-person the interpretive core for “attention to this actor,” or a secondary lens under dossier series?

### Anchors / interpretation

- [ ] **T10** Reframe historical anchors: attach day excerpts as footnotes to **person** rows (series context), not as the ranked object.
- [ ] **T11** Notebook: replace or demote §4/§5 person–day tables; show person-over-series first.

### Close

- [ ] **T12** SvZ + DECISIONS: mark M5 done; handoff for any further corpus expansion (other topics, 18c).

---

## Out of scope (this plan)

- Full biography scrape
- Changing global RPP defaults
- Province cosine redesign
- New topics beyond passport until dossier-series aggregates are stable

## Success

Stakeholders can answer “who is surprising **on this dossier series**?” and (pilot) “who is surprising **on days this person is mentioned**?” without treating a single date as the topic.
