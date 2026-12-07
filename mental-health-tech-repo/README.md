# Mental Health in the Technology Workplace

**A statistical analysis of workplace factors and treatment-seeking behavior**

[![reproduce](https://github.com/htngochan2802/mental-health-tech/actions/workflows/reproduce.yml/badge.svg)](https://github.com/htngochan2802/mental-health-tech/actions/workflows/reproduce.yml)

Final Individual Project, Mental Health in the Technology Workplace: A Statistical Analysis of Workplace Factors
and Treatment-Seeking Behavior (Faculty of Data Science and AI, National Economics University).
Author: `Hoang Thi Ngoc Han` · `htngochan2802@gmail.com`

This repository contains the **data, a single-file analysis pipeline, and the IEEE-style paper**. Every number and figure in the paper is produced by `analysis.py`.

## 1. Research questions

- **RQ1.** Is family history of mental health conditions associated with seeking treatment?
- **RQ2.** Is workplace mental health support associated with seeking treatment?
  - **RQ2a (awareness):** do employees who _know_ their employer's policies seek treatment more often?
  - **RQ2b (presence):** among those who know, does a policy that _exists_ (Yes vs No) matter?

Main findings (OSMI survey, n = 1,259; associations, not causal effects):

- Treatment was sought by 74.2% of respondents with a family history vs 35.5% without (chi-square(1) = 179.8, Cramér's V = 0.38; adjusted OR = 4.87, 95% CI 3.76–6.31).
- Workplace support is associated with treatment mainly through **awareness**; knowing one's care options had an adjusted OR of 2.54 (1.84–3.51), after which the number of policies known or present added little.

## 2. Repository layout

```
analysis.py                 # the whole pipeline in ONE file (see section 4)
requirements.txt            # 5 dependencies
data/survey.csv             # raw data (OSMI Mental Health in Tech Survey)
output/                     # generated: results.txt, cleaned data, tables, figures
paper/
  main.tex, main.pdf        # IEEE conference-style paper
  figures/                  # copies of output/fig*.png used by the paper
.github/workflows/reproduce.yml   # CI: re-runs the pipeline and compiles the paper
```

## 3. Quick start

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py                   # ~ a few seconds; writes ./output
```

| Option             | Meaning                                                             |
| ------------------ | ------------------------------------------------------------------- |
| `--data PATH`      | input CSV (default `data/survey.csv`; falls back to `./survey.csv`) |
| `--out DIR`        | output directory (default `output`)                                 |
| `--paper-figs DIR` | also copy the figures into `DIR` (e.g. `paper/figures`)             |
| `--skip-figures`   | numbers only                                                        |
| `--quiet`          | write `results.txt` without printing to the console                 |

The analysis is deterministic (no random sampling): repeated runs give identical numbers. Tested with Python 3.12, pandas 3.1, numpy 2.5, SciPy 1.18, statsmodels 0.15, matplotlib 3.11.

## 4. Pipeline (all inside `analysis.py`)

Analysis decisions (age range, category levels, item lists, baseline model formula) are collected in the **CONFIGURATION** block at the top of the file.

| #   | Function              | What it does                                                | Paper section                | Output                                          |
| --- | --------------------- | ----------------------------------------------------------- | ---------------------------- | ----------------------------------------------- |
| 1   | `clean_data`          | Cleaning, recoding, derived variables                       | II-B                         | `cleaned_survey.csv`                            |
| 2   | `describe`            | Descriptive statistics                                      | III-A (Table I)              | `results.txt`                                   |
| 3   | `analyse_rq1`         | Chi-square, Cramér's V, Fisher, odds ratio, gender strata   | III-B                        | Fig. 1                                          |
| 4   | `analyse_measurement` | KR-20, KMO, Bartlett, tetrachoric correlations, EFA         | II-C, III-C                  | Fig. 2                                          |
| 5   | `analyse_rq2_items`   | Item-level tests, Holm correction                           | III-D                        | `rq2_tests.csv`, appendix Fig. 5 and 6          |
| 6   | `fit_models`          | Logistic regression M0–M3, VIF, Hosmer–Lemeshow, robustness | II-E                         | `results.txt`                                   |
| 7   | `analyse_awareness`   | Refined RQ2: awareness vs presence (M4, M5)                 | III-E, III-F (Tables II–III) | `rq2_awareness_vs_presence.csv`, Fig. 3, Fig. 4 |
| 8   | `make_figures`        | All six figures                                             | —                            | `fig1`–`fig6`                                   |

Figure numbering: the paper's Fig. 1 = `fig1_rq1_family_history.png`, Fig. 2 = `fig5_measurement.png`, Fig. 3 = `fig6_awareness_vs_presence.png`, Fig. 4 = `fig4_forest_plot.png`, appendix Fig. 5 = `fig2_rq2_support_items.png`, appendix Fig. 6 = `fig3_index_dose_response.png`.

## 5. Data

- **Source:** OSMI (Open Sourcing Mental Illness), _Mental Health in Tech Survey_, https://osmihelp.org/research. `<add the exact dataset URL and access date>`
- **File:** `data/survey.csv`, 1,259 rows × 27 columns, included unchanged.
- **Licence / terms:** `<check the OSMI dataset licence before making the repository public>`.
- Self-selected, cross-sectional online survey (79% male, 60% US): results describe associations within this sample only.

## 6. Key analytic decisions (assumptions to check)

1. **Age** outside 18–75 (8 rows, e.g. −1726, 99999999999) set to missing; those rows are dropped from regressions only (n = 1,251).
2. **Gender** free text (40+ spellings) recoded to Male / Female / Other; "Other" (n = 14) is never interpreted on its own.
3. **Country** grouped to US / UK / Canada / Other. Missing `self_employed` (18) coded "No".
4. **"Don't know" / "Not sure"** is a substantive answer (lack of awareness), not missing data.
5. **`work_interfere`** excluded: it is a consequence of having a condition and is missing for 21%.
6. **`leave`** excluded from the refined RQ2: not a yes/no policy and answered with hindsight by people who used it.
7. **`care_options`** asks whether the respondent _knows_ the care options their employer provides; it is a knowledge item modelled separately (`knows_care`). _Verify this wording against the OSMI codebook._
8. **Tests:** chi-square (expected counts ≥ 5), Cramér's V as effect size, Fisher's exact test for 2×2 contrasts and small subgroups, Holm correction over the six item-level tests (the awareness/presence table is exploratory and uncorrected).
9. **Measurement (Family A):** items dichotomised; tetrachoric correlations approximated with the cosine-π formula; principal-axis factoring. KMO, Bartlett's test and AUC are implemented directly in `analysis.py` (no extra dependencies).
10. **Logistic regression:** outcome = treatment; covariates = family history, age/10, gender, country, remote, tech company, self-employment, company size.

## 7. Limitations

Cross-sectional, self-selected sample; "policy present" means _perceived_ present; possible reverse causation (people in treatment learn about services); the refinement of RQ2 followed an exploratory look at the data and needs replication on new data.

## 8. Continuous integration

`.github/workflows/reproduce.yml` runs on every push and pull request to `main`:

1. **analysis** — installs `requirements.txt`, runs `python analysis.py`, uploads `output/` as an artifact.
2. **paper** — takes the freshly generated figures and compiles `paper/main.tex` (IEEEtran) with `xu-cheng/latex-action`, uploading `main.pdf` as an artifact.

## 9. Compile the paper locally

```bash
cd paper
pdflatex main.tex && pdflatex main.tex     # run twice so cross-references resolve
```

Requires a TeX distribution with the `IEEEtran` class (TeX Live: `texlive-publishers`; MiKTeX installs it on demand). Overleaf works out of the box.

## 10. AI-assistance statement

`<Describe truthfully how generative AI was used (e.g. drafting code and text) and what you verified yourself.>`

## 11. References

See `paper/main.tex` (bibliography) for all cited sources.
