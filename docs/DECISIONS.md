# Decision Log

Record durable methodological and architectural decisions here. Keep entries short enough to scan.

## Template

### YYYY-MM-DD: Decision title

- **Context:** What changed or what result forced a choice?
- **Decision:** What did we decide?
- **Reason:** Why is this the right tradeoff now?

## 2026-09-15: Default memory exponential decay

- **Context:** Step 2 beslispunt after spike demo vs naive A-E
- **Decision:** Library default memory=decay gamma=0.99; window kept via compare_naive_window_decay for naive-RPP side-by-side
- **Reason:** Decay discriminates rare spikes more sharply; window remains interpretable for comparison plots

## 2026-09-15: Subject-conditioned surprise is RPP crux

- **Context:** Global S dampens multi-day presence (habituation OK); structural subject attention must not be erased by non-topic routine
- **Decision:** After Step 4, implement subject-gated Bayesian RPP S^(x) with notebook demo contrasting global dampening vs subject-layer signal
- **Reason:** Interpretive core of RPP is dossier/subject attention, not only attendance habit

## 2026-09-15: T_x sequence topic then person-linked

- **Context:** Step 6 corpus pilot beslispunt
- **Decision:** Use passport topic calendar as Phase A production gate; then compare person-linked mention days T_x(i) on ID overlap
- **Reason:** Topic gate matches dossier-day interpretation; person-linked is stricter and needs coverage work

## 2026-09-15: Province prior = sensitivity only (not default)

- **Context:** Notebook §2 prior-sensitivity: late Zeelander vs Holland-heavy assembly; `baseline="province"` vs GAB vs Laplace
- **Decision:** Keep Global Assembly (Optie 3) as product default. Province-mate prior stays API/notebook sensitivity (`baseline="province"`, `province_of=...`).
- **Reason / readout (do not forget):**
  - First absences: `S_province` ≪ `S_gab` — sparse provinciegenoten → absence not surprising
  - First presence: `S_province` ≫ `S_gab` — same prior → presence *is* surprising
  - GAB pulls late entrants toward assembly-wide (often Holland-dominated) rate; province keeps them with their gewest
  - Do not use as default: conflates gewest identity with attendance pattern (framework §3.2)
- **Where:** `docs/RPP_BAYESIAN_FRAMEWORK.md` §3.2; notebook `00_task_overview.ipynb` §2; `rpp_bayes.compute_bayesian_rpp(..., baseline="province")`

## 2026-09-16: M4 historical anchors closed

- **Context:** Step 12 names/context + province enrichment + notebook §5
- **Decision:** Close M4. Anchors join top-k to `gnb_persons_id_name`, province via deputies→delegates name match, passport-day excerpts; interpretive only (no new S).
- **Reason:** Tail is readable for stakeholders (e.g. 1630-04-20 Zeeland extraordinaris); further biography/person-linked T_x(i) is out of scope for this plan.
- **Where:** `rpp_high_s_historical_anchors`; notebook `00_task_overview.ipynb` §5; `eval_historical_anchors.py`

## 2026-09-16: Subject unit = series (dossier or mentioned person), not one date

- **Context:** Day-level high-S / anchors invite reading one calendar day as “the topic” — as empty as one-day global RPP.
- **Decision:** Primary subject claim is person-level surprise aggregated over a gate series: dossier calendar \(T_x\) or person-linked \(T_x(i)\). Person–day \(S_{i,t}^{(x)}\) is diagnostic only.
- **Reason:** Subject memory only exists across multiple topic (or mention) days; a single date is not a dossier.
- **Where:** `plans/subject_units_dossier_person.md` (M5); `docs/RPP_BAYESIAN_FRAMEWORK.md` §6b
