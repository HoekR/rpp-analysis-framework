# Bayesian Residual Presence Profile (RPP)

Central formalization of the Bayesian RPP methodology for the States General / Republic attendance setting. Dual audience: historians and stakeholders (intuitive layer) and implementers / LLMs (formal layer).

---

## 1. Conceptuele laag — van tellen naar verrassing

### Voor historici & stakeholders

Klassieke aanwezigheidsanalyses tellen **of** iemand er was: aanwezig (`A = 1`) of afwezig (`A = 0`). Het naïeve residuale profiel vergelijkt die waarneming met een verwachting `E` en rapporteert `A − E`. Dat is intuïtief, maar:

- een “altijd aanwezige” afgevaardigde scoort bij elke routinevergadering alsnog een kleine afwijking;
- een zeldzame aanwezigheid bij een uitzonderlijk dossier (bijv. vloot) valt makkelijk weg in dezelfde schaal.

Het Bayesiaanse RPP herformuleert de vraag naar een **verrassingsmeter**:

> Hoe onverwacht is deze aanwezigheid (of afwezigheid), gegeven wat we tot nu toe over deze persoon wisten?

De score \(S_{i,t} \ge 0\) is nul wanneer de waarneming volledig past bij de eerdere overtuiging, en stijgt wanneer de waarneming de overtuiging dwingt te herzien. Routine dempt zichzelf (“gewenning”); incidentele pieken blijven scherp zichtbaar.

### Voor LLM & codebase

- Input: binary (or count) presence series \(A_{i,t}\) for individual \(i\) at discrete time \(t\) (calendar day as `pd.Period` with `freq="D"` when pre-1678).
- Output: non-negative surprise \(S_{i,t} = D_{\mathrm{KL}}(\text{Posterior}_{i,t} \parallel \text{Prior}_{i,t})\).
- Naive residual \(A - E\) is retained only as a **comparison baseline**, not as the primary scientific claim.

---

## 2. Formele wiskunde

### 2.1 Individuen — Beta–Binomial

Latent presence probability \(\theta_{i,t} \in (0,1)\).

**Prior** (before observing day \(t\)):


$$
\theta_{i,t} \sim \mathrm{Beta}(\alpha_{i,t}, \beta_{i,t})
$$


**Likelihood** (binary presence):


$$
A_{i,t} \mid \theta_{i,t} \sim \mathrm{Bernoulli}(\theta_{i,t})
$$


**Posterior**:


$$
\theta_{i,t}^{\mathrm{post}} \sim \mathrm{Beta}(\alpha_{i,t} + A_{i,t},\; \beta_{i,t} + 1 - A_{i,t})
$$


**Surprise** (KL from posterior to prior; direction encodes “how much belief moved”):

$$
S_{i,t}
  = D_{\mathrm{KL}}\bigl(
      \mathrm{Beta}(\alpha_{i,t}+A_{i,t},\,\beta_{i,t}+1-A_{i,t})
      \;\parallel\;
      \mathrm{Beta}(\alpha_{i,t},\,\beta_{i,t})
    \bigr)
$$

Closed form via digamma \(\psi\) and log-beta \(B\):

$$
D_{\mathrm{KL}}\bigl(\mathrm{Beta}(\alpha',\beta') \parallel \mathrm{Beta}(\alpha,\beta)\bigr)
= \ln\frac{B(\alpha,\beta)}{B(\alpha',\beta')}
  + (\alpha'-\alpha)\,\psi(\alpha')
  + (\beta'-\beta)\,\psi(\beta')
  - (\alpha'+\beta'-\alpha-\beta)\,\psi(\alpha'+\beta').
$$

Implementation note: evaluate with `scipy.special.betaln` and `scipy.special.psi` (numerically stable).

### 2.2 Kollektieven — Gamma–Poisson

For aggregate counts \(Y_{g,t}\) (gewestdag, commissie, zittingsblok) with rate \(\lambda_{g,t}\):


$$
\lambda_{g,t} \sim \mathrm{Gamma}(a_{g,t}, b_{g,t}),
\quad
Y_{g,t} \mid \lambda_{g,t} \sim \mathrm{Poisson}(\lambda_{g,t}).
$$


Posterior Gamma parameters update conjugately; surprise is again


$$
S_{g,t} = D_{\mathrm{KL}}(\text{Posterior}_{g,t} \parallel \text{Prior}_{g,t}).
$$


Use the individual Beta–Binomial path as the default product surface; Gamma–Poisson is the collective extension when the analysis unit is a count, not a person-day.

### 2.3 Unicode-vriendelijke notatie (mobiel / plain text)

| Symbool | Plain | Betekenis |
|---------|-------|-----------|
| \(S_{i,t}\) | `S[i,t]` | verrassing / KL-score |
| \(\theta_{i,t}\) | `theta[i,t]` | latente aanwezigheidskans |
| \(\alpha, \beta\) | `alpha, beta` | Beta-parameters |
| \(t_{\mathrm{start}}\) | `t_start` | eerste observeerbare dag van \(i\) |
| \(w\) | `w` | sliding-window lengte (dagen) |
| \(\gamma\) | `gamma` | exponential-decay factor |

---

## 3. Causale waarborgen & initialisatie

### 3.1 Gekozen: Optie 3 — Global Assembly Baseline

When individual \(i\) enters at \(t_{\mathrm{start}} > 1\) (late arrival), the prior at entry is **not** invented from \(i\)'s future behaviour. Instead:

1. Compute the **assembly-wide** empirical presence rate on \([1, t_{\mathrm{start}})\), excluding \(i\).
2. Encode that rate as a weakly informative Beta prior \((\alpha_0, \beta_0)\) (Global Assembly Baseline).
3. Only thereafter update with \(i\)'s own observations.

This is **pre-hoc**: the initializer uses only information available at \(t_{\mathrm{start}}\).

### 3.2 Verworpen opties (data leakage)

| Optie | Idee | Waarom verworpen |
|-------|------|------------------|
| Provinciale homogeniteit | Prior = provinciegenoten | Verworpen als **productdefault** (verwart gewestidentiteit met aanwezigheid; risico op lekkende samenstelling). Beschikbaar als **`baseline="province"`** sensitiviteit (pre-hoc mates only; fallback → global assembly) |
| Post-hoc roldefinities | Prior of maskering op basis van later vastgestelde rollen | Leakt toekomstige kennis in \(t_{\mathrm{start}}\) |
| Uninformative-only (Optie 1) als default | Laplace \(\mathrm{Beta}(1,1)\) voor iedereen | Valide als sensitiviteitscheck, te zwak als causale baseline voor late entrants |

Optie 1 (`laplace`) en provinciale mates (`province`) blijven beschikbaar voor **prior-sensitivity** plots (inspectie-notebook §2), niet als productdefault.

**Readout uit §2-demo (late Zeelander / sparse mates):** bij eerste afwezigheden is \(S^{\mathrm{province}} \ll S^{\mathrm{GAB}}\); bij eerste aanwezigheid is \(S^{\mathrm{province}} \gg S^{\mathrm{GAB}}\). GAB trekt late entrants naar assembly-brede (vaak Holland-gedomineerde) rate; province houdt ze bij hun gewest — daarom sensitiviteit, geen default. Zie `docs/DECISIONS.md` (2026-09-15 province prior).

---

## 4. Geheugenmodellen

Belief parameters \((\alpha, \beta)\) must forget or window old evidence so that career-long attendance does not permanently freeze surprise.

### 4.1 Sliding window (\(w\))

Retain only the last \(w\) person-days when forming the prior for day \(t\). Simple, interpretable (“laatste jaar”), abrupt cut-off at the window edge.

Default candidate for comparison plots: \(w = 365\).

### 4.2 Exponential decay (\(\gamma\))

Down-weight past pseudo-counts by \(\gamma \in (0,1]\) each step (or each day). Smooth forgetting; no hard horizon.

**Library default:** \(\gamma = 0.99\) (`memory="decay"`). Sliding window remains available for side-by-side comparison with naive \(A - E\).

---

## 5. Voorzittersrol (`is_president`) en Cosine Similarity

### 5.1 Roterende voorzitter — `is_president`

In the States General the chair rotates. Presence while chairing is institutionally constrained and is **not** the same behavioural signal as ordinary delegate presence.

- Source field: boolean (or 0/1) flag `is_president` on the person–day grain.
- Methodological rule: chair-days may be **masked** out of the Bayesian update (optional in the data contract; see Step 2).
- Masking is applied from a **contemporaneous** flag only — never inferred post-hoc from later career titles (same leakage ban as §3.2).

Stakeholder reading: “We do not treat mandatory chair attendance as a surprise about political interest.”

### 5.2 Intergewestelijke Cosine Similarity

After (masked) Bayesian RPP series are available, gewest-level profile vectors can be compared with cosine similarity:


$$
\mathrm{cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}\cdot\mathbf{v}}{\lVert\mathbf{u}\rVert\,\lVert\mathbf{v}\rVert}
$$


Typical construction: aggregate \(S_{i,t}\) (or posterior means) into gewest–topic or gewest–time feature vectors, then compare pairs of gewesten. This is a **downstream descriptive** layer; it does not replace \(S_{i,t}\) as the primary unit of surprise.

---

## 6. Relatie tot naïef RPP

| | Naïef \(A - E\) | Bayesiaans \(S_{i,t}\) |
|--|----------------|------------------------|
| Schaal | kan negatief | \(\ge 0\) |
| Routine | blijft “ruisen” | dempt bij herhaling |
| Late entrants | ad-hoc \(E\) | Global Assembly Baseline |
| Voorzitter | meestal niet gescheiden | optionele `is_president`-maskering |

---

## 6b. Beperking van globale \(S\): gewenning vs structurele subject-aandacht

Globale attendance-surprise dempt na herhaalde aanwezigheid. Dat is **gewenst** voor habitualiteit (“komt toch altijd”), maar **ongewenst** als de meerdaagse aanwezigheid structurele aandacht voor een dossier/onderwerp is.

**Crux (Step 5):** subject-geconditioneerde surprise \(S_{i,t}^{(x)}\) via `compute_bayesian_rpp_subject(presence, subject_days)` — Beta-KL updates alleen op dagen \(t \in T_x\). Op niet-\(x\)-dagen bevriest de subject-laag (geen kalender-decay), zodat ongerelateerde zittingsaanwezigheid de dossier-laag niet laat wennen.

**Eenheid van analyse (M5):** de primaire claim is **persoon over een reeks**, niet één kalenderdag. Twee gates:

1. **Dossier-reeks** \(T_x\) — topic-kalender (bijv. passport-dagen).
2. **Genoemde persoon** \(T_x(i)\) — dagen waarop persoon \(i\) in het dossier-tekst voorkomt.

Persoon–dag \(S_{i,t}^{(x)}\) blijft diagnostisch (waar bewoog het geloof?). Aggregaten over \(T\) (som / mean) zijn de stakeholder-readout. Zie `plans/subject_units_dossier_person.md`.

| Laag | Vraag | Dempt bij… |
|------|-------|------------|
| Globaal \(S_{i,t}\) | Verrassende aanwezigheid *überhaupt*? | Herhaalde zittingsaanwezigheid |
| Subject \(S_{i,t}^{(x)}\) | Verrassend *gegeven onderwerp \(x\)*? | Herhaalde aanwezigheid *op \(x\)-dagen* (specialist), niet op willekeurige dagen |

---

## 7. Artefacten in deze repo (gepland)

| Artefact | Pad | Rol |
|----------|-----|-----|
| Dit document | `docs/RPP_BAYESIAN_FRAMEWORK.md` | Normatieve specificatie |
| Referentiemodule | `tasks/01_rpp_analysis/scripts/rpp_bayes.py` | `compute_bayesian_rpp()` + `compute_bayesian_rpp_subject()` |
| Inspectie-notebook | `tasks/01_rpp_analysis/00_task_overview.ipynb` | Sensitiviteit, gewenning, subject-demo (§4) |
| Uitvoeringsplan | `plans/rpp_documentation_setup.md` | Stepped agent workflow |

---

## 8. Open beslispunten (niet hier beslecht)

1. ~~Default geheugen: sliding window \(w=365\) vs exponential decay \(\gamma=0.99\).~~ → **besloten: decay \(\gamma=0.99\)**; window blijft voor vergelijking.
2. Exacte sterkte van de Global Assembly Baseline prior (pseudo-count magnitude).
3. Of `is_president`-maskering standaard **aan** of **opt-in** is in de API.
