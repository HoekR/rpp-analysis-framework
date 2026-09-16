# Stepped Plan: RPP Bayesian Framework Formalization & Implementation

## Context & Doel
Formele vastlegging en implementatie van het Bayesiaanse Residual Presence Profile (RPP) binnen de `rpp-analysis-framework` repository. Het doel is de transitie van de naïeve $A - E$ afwijking naar de Kullback-Leibler divergentie ($S_{i,t}$), inclusief pre-hoc causale initialisatie via de Global Assembly Baseline (Optie 3).

## Regels voor de AI Agent (Cursor / Copilot)
1. Voer MINDER dan 1 stap tegelijk uit.
2. Wacht na ELKE stap op expliciete menselijke goedkeuring ("GO").
3. Neem geen zelfstandige besluiten over drempelwaarden of logica; toon het `Intermediate Result` in de chat en vraag om keuzes.
4. Werk na het afronden van een subtaak de projectstatus en metrieken bij via `python scripts/svz.py`.

---

### Step 1: Inhoudelijke Formalisering (`docs/RPP_BAYESIAN_FRAMEWORK.md`)
* **Status:** done (GO 2026-09-15)
* **Actie:** Maak de centrale documentatie aan waarin zowel de menselijke/stakeholder-uitleg als de wiskundige/LLM-definitie geconsolideerd worden.
* **Inhoud:**
  1. **Conceptuele laag:** Transitie van "fysiek tellen" naar "verrassingswaarde" ($S_{i,t} \ge 0$).
  2. **Formele wiskunde:** Beta-Binomial model voor individuen en Gamma-Poisson voor kollektieven, met expliciete uitschrijving van $D_{\text{KL}}(\text{Posterior} \parallel \text{Prior})$.
  3. **Causale waarborgen:** Verantwoording van Optie 3 (*Global Assembly Baseline*) op $t_{\text{start}}$, en expliciete verwerping van provinciale homogeniteit en *post-hoc* roldefinities (ter voorkoming van data leakage).
  4. **Geheugenmodellen:** Vaste venstergrootte ($w$) versus Exponential Decay ($\gamma$).
  5. **Voorzittersrol & intergewestelijke vergelijking:** Korte sectie over de `is_president`-vlag en Cosine Similarity tussen gewestprofielen.
* **Intermediate Result:** Toon de gegenereerde Markdown-structuur ter inspectie in de chat.
* **Beslispunt:** Is de balans tussen de intuïtieve uitleg ("Verrassingsmeter") en de formele notatie naar wens?

---

### Step 2: Referentie-Module (`tasks/01_rpp_analysis/scripts/rpp_bayes.py`)
* **Actie:** Schrijf de gevectoriseerde Python-module voor de Bayesiaanse RPP-berekening.
* **Logica:**
  1. Implementeer `compute_bayesian_rpp()` op basis van `numpy` en `scipy.special` (`betaln`, `psi`).
  2. Bouw automatische afhandeling in voor $t_{\text{start}} > 1$ (latere instroom van afgevaardigden) met de Global Assembly Baseline als initialisator.
  3. Bouw ondersteuning in voor zowel de sliding window ($w$) als exponential decay ($\gamma$).
  4. Borg dat de datastructuur **optioneel** rekening houdt met voorzittersmaskering (`is_president`), zodat aanwezigheid onder voorzitterschap buiten de RPP-update kan blijven.
  5. Voeg een ingebouwde test-suite toe op synthetische aanwezigheidsdata.
* **Intermediate Result:** Uitvoer van een testrun waarin een gesimuleerde "verrassings-spike" (bijv. zeldzame aanwezigheid bij een Vloot-dossier) correct scherp piekt vergeleken met routine-aanwezigheid.
* **Beslispunt:** Gebruiken we standaard sliding window ($w=365$) of exponential decay ($\gamma=0.99$) als standaardinstelling?
* **Besluit (2026-09-15):** default = exponential decay ($\gamma=0.99$); window blijft beschikbaar voor vergelijking met naïef RPP (`compare_naive_window_decay`).
* **Status:** done (GO → Step 3)

---

### Step 3: Gevoeligheids- & Inspectie Notebook (`tasks/01_rpp_analysis/00_task_overview.ipynb`)
* **Status:** done (GO 2026-09-15; province prior sensitivity toegevoegd)
* **Actie:** Bouw het overzicht-notebook voor visuele verificatie en vergelijking.
* **Inhoud:**
  1. **Naïef vs. Bayesiaans:** Vergelijkende tijdreeksgrafiek van $A - E$ versus $S_{i,t}$ op testdata.
  2. **Prior sensitivity:** Optie 1 (Laplace), Optie 3 (Global Assembly), en **province** (pre-hoc provinciegenoten — sensitivity only, niet default).
  3. **Visualisatie van routine-demping:** Demonstratie van hoe een meerdaagse aanwezigheidsreeks de verrassingspiek geleidelijk uitdempt (gewenningseffect).
* **Intermediate Result:** Rendered grafieken of samenvattende tabellen van de twee vergelijkende analyses.
* **Beslispunt:** Zijn de grafische as-indelingen en drempelwaarden voor de visualisaties helder voor stakeholders?

---

### Step 4: Project State Initialisatie & SvZ Borging
* **Status:** done (GO 2026-09-15)
* **Actie:** Draai het SvZ CLI-script om de projectstatus en metrieken deterministisch vast te leggen.
* **CLI Commando's:**
  ```bash
  python scripts/svz.py metric S0 Framework "Bayesian_KL_Divergence"
  python scripts/svz.py metric S0 Initializer "Global_Assembly_Baseline_Opt3"
  python scripts/svz.py update S0 done
  python scripts/svz.py update S1 inprogress
  ```
* **Intermediate Result:** Toon de SvZ-uitvoer (status S0/S1 + vastgelegde metrieken) in de chat.
* **Beslispunt:** Kloppen de metrieknamen en statusovergangen met de beoogde projectfase?

---

### Step 5: Subject-geconditioneerde surprise (crux) + notebook demo
* **Status:** done (GO 2026-09-15 — door naar corpus, met voorbehoud over gevolgen)
* **Beslispunt:** ~~Is gating helder genoeg voor corpus?~~ → ja, voorzichtige pilot; gevolgen expliciet open houden.

---

### Step 6: Corpus-pilot subject-RPP (voorzichtig)
* **Status:** done — **besluit:** eerst topic-kalender, daarna person-linked
* **Actie:** Beperkte run op echte data zonder full production write.
  1. `gnb_deputy_presence` + `gnb_passport_mentions` via `data_io`.
  2. Phase A \(T_x\) = unie van passport-resolutiedagen (**topic-gate; gekozen basis**).
  3. Phase B \(T_x(i)\) = person-linked mention-dagen (vergelijking op ID-overlap).
  4. Script: `tasks/01_rpp_analysis/scripts/corpus_subject_pilot.py`.
* **Niet in deze stap:** volledige parquet-write, president-masking.
* **Besluit (2026-09-15):** topic calendar eerst; person-linked als volgende vergelijkingslaag.
* **Open:** spaarzame person-\(T_x\), ID-dekking (38 overlap / 147 presence), decay op dunne reeksen.

---

### Step 7: Write topic-calendar Bayesian RPP (production gate)
* **Status:** done (GO 2026-09-15)
* **Actie:** Schrijf matrices via `data_io.save_parquet` / `save_semi_structured`.
  - `rpp_bayesian_global_gnb`
  - `rpp_bayesian_passport_topic_gnb` (**topic \(T_x\)**)
  - `rpp_bayesian_passport_pilot_summary`
  - Script: `tasks/01_rpp_analysis/scripts/build_corpus_bayesian_rpp.py`
* **Niet geschreven:** person-linked full matrix (compare-only tot coverage/decay helder zijn).

---

### Step 8: Intergewestelijke cosine — globaal (decay, unmasked)
* **Status:** done (GO 2026-09-15; **herbouwd** op `attendance_1610_1630` / `delegates_1610_1630`)
* **Actie:** Pairwise cosine tussen gewest–time profielen uit decay Bayesian \(S\).
  1. Bron: `republic_delegates_data` release (niet dunne `gnb_deputies_info`).
  2. Typo-fix: `Overijsel` → `Overijssel` bij laden.
  3. Wide presence → `compute_bayesian_rpp` (decay, unmasked) → mean \(S\) per gewest → cosine.
  4. Script: `tasks/01_rpp_analysis/scripts/eval_province_cosine.py`.
  5. Outputs: `presence_delegates_1610_1630`, `rpp_bayesian_global_delegates_1610`, `rpp_province_cosine_global`, summary.
* **Memory:** decay; **geen** `mask_presidents`.
* **Niet in deze stap:** voorzitterschapsmaskering (Step 9), person/topic-staart (Step 10).


---

### Step 9: Intergewestelijke cosine — voorzitterschapsmaskering
* **Status:** done (GO 2026-09-15) — mean |Δ| klein (~0.0007); grootste daling Holland–Utrecht ≈ −0.005
* **Actie:** Zelfde cosine-pipeline op Bayesian \(S\) met `mask_presidents=True`; contrast Δ t.o.v. Step 8.
  1. `uv run python tasks/01_rpp_analysis/scripts/eval_province_cosine.py --step 9`
  2. Outputs: `rpp_bayesian_masked_delegates_1610`, `rpp_province_cosine_masked`, `rpp_province_cosine_delta`, summary.
* **Deliverable:** Δ cosine / rank-shift; niet alleen een tweede matrix.
* **Intermediate Result:** 4717 chair person-days gemaskeerd; geweststructuur nauwelijks verschoven t.o.v. Step 8.

---

### Step 10: High-\(S\) staart — person/topic
* **Status:** done (GO 2026-09-15; **gate fix 2026-09-16**) — re-run after label-aligned \(T_x\)
* **Actie:** Top-\(k\) / percentiel validatie op subject-gated \(S^{(x)}\) vs global vs naïef op passport \(T_x\).
  1. Script: `tasks/01_rpp_analysis/scripts/eval_high_s_tail.py`
  2. Output: `rpp_high_s_tail_eval`
  3. Notebook §7 voor inspectie
* **Bugfix (2026-09-16):** gate + `align_to_presence` used sorted build order vs unsorted `gnb_deputy_presence` by position → wrong days. Fixed: calendar-date reindex; `topic_gate_for_presence` preserves presence order.
* **Success metric:** staart (overlap / rank-lift), niet overall means.
* **Apart van:** Steps 8–9 provincie-cosine.

---

### Step 11: Side-by-side high-\(S\) — frozen naive vs Bayesian
* **Status:** done (GO 2026-09-16; **re-run after Step 10 gate fix**) — top-25 naive∩topic = 1; topic∩global = 2
* **Actie:** Top-\(k\) / Jaccard op passport \(T_x\): frozen naive vs Bayesian global/topic.
  1. Naive artifact: **`rpp_deputy_norm`** (GNB-aligned L2 of \(A-\)row-mean).
  2. Skip `rpp_1610` (G00… ids, 0 person overlap) and `rpp_1610_passport` (person×person, not time×person).
  3. Script: `tasks/01_rpp_analysis/scripts/eval_naive_bayes_compare.py`
  4. Output: `rpp_bayesian_compare_summary`
* **Niet in deze stap:** matrix-rebuild, 18e eeuw, provincie-cosine vs naive, historical anchors.
* **Success metric:** staart overlap / Jaccard (niet overall means).
* **Intermediate Result:** pair metrics + top person-days table in chat.

---

### Step 12: Historical anchors — namen + passport-dag context
* **Status:** done (GO 2026-09-16; notebook §5 + M4 closed)
* **Actie:** Join Step 10 top-\(k\) person-days to readable identity + day context.
  1. Names: **`gnb_persons_id_name`** (warm; 25/25 coverage) — not thin `gnb_deputies_info`.
  2. Context: `gnb_passport_mentions` excerpt(s) per date; flag `mentioned_in_resolution`.
  3. Province: `gnb_deputies_info` first, else name-match to `delegates_1610_1630` (+ surname-unique fallback); 25/25 on top-\(k\).
  4. Script: `tasks/01_rpp_analysis/scripts/eval_historical_anchors.py`
  5. Output: `rpp_high_s_historical_anchors`
  6. Notebook: `00_task_overview.ipynb` §5
* **Niet in deze stap:** full-matrix annotate, person-linked \(T_x(i)\), external biography scrape.
* **Success metric:** named coverage + interpretable day excerpts (not new S metrics).
* **Intermediate Result:** top table with names; 1630-04-20 = Nicolaï + van der Hooge (Zeeland extraordinaris; *mentioned*); province enrichment GO 2026-09-16; M4 closed.
