#!/usr/bin/env python3
"""
Mental Health in the Technology Workplace
A statistical analysis of workplace factors and treatment-seeking behaviour

Data   : OSMI "Mental Health in Tech Survey" (survey.csv, n = 1,259)
Paper  : paper/main.tex   (every number and figure is produced by this file)

USAGE
    python analysis.py                                   # uses data/survey.csv, writes ./output
    python analysis.py --data survey.csv --out output
    python analysis.py --paper-figs paper/figures        # also copy figures into the paper
    python analysis.py --skip-figures                    # numbers only (fast, no matplotlib output)

PIPELINE (each stage is one function below; they run in this order)
    1  clean_data           cleaning, recoding, derived variables      -> paper II-B
    2  describe             descriptive statistics (Table I)           -> paper III-A
    3  analyse_rq1          chi-square, Cramer's V, Fisher, OR         -> paper III-B
    4  analyse_measurement  KR-20, KMO, Bartlett, tetrachoric, EFA     -> paper II-C, III-C
    5  analyse_rq2_items    item-level tests with Holm correction      -> paper III-D
    6  fit_models           logistic regression M0-M3 + diagnostics    -> paper II-E
    7  analyse_awareness    refined RQ2: awareness vs presence (M4-M5) -> paper III-E, III-F
    8  make_figures         Fig. 1-6                                   -> paper figures

OUTPUTS (in --out)
    results.txt   every number quoted in the paper
    cleaned_survey.csv, rq2_tests.csv, rq2_awareness_vs_presence.csv
    fig1_rq1_family_history.png ... fig6_awareness_vs_presence.png

Only pandas, numpy, scipy, statsmodels and matplotlib are required. The analysis is
deterministic (no random sampling), so repeated runs give identical numbers.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # no display needed (works on servers / CI)
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint

# ==========================================================================
# CONFIGURATION  (analysis decisions live here, not buried in the code)
# ==========================================================================
AGE_RANGE = (18, 75)                       # ages outside are treated as data-entry errors
GENDER_LEVELS = ["Male", "Female", "Other"]
COUNTRY_LEVELS = ["United States", "United Kingdom", "Canada", "Other"]
SIZE_LEVELS = ["1-5", "6-25", "26-100", "100-500", "500-1000", "More than 1000"]

# The six workplace items and their short labels
SUPPORT = {"benefits": "Employer provides MH benefits",
           "care_options": "Knows care options",
           "wellness_program": "MH discussed in wellness programme",
           "seek_help": "Employer gives resources to seek help",
           "anonymity": "Anonymity protected when using MH resources",
           "leave": "Ease of medical leave for MH"}
# Which answers count as "supportive" for each item
SUPPORTIVE = {"benefits": ["Yes"], "care_options": ["Yes"], "wellness_program": ["Yes"],
              "seek_help": ["Yes"], "anonymity": ["Yes"], "leave": ["Very easy", "Somewhat easy"]}
UNAWARE = ["Don't know", "Not sure"]
# Refined RQ2: the four items that describe an employer POLICY. 'care_options' is a knowledge
# item (modelled separately as knows_care) and 'leave' is excluded (see README / paper III-D).
POLICY_ITEMS = ["benefits", "wellness_program", "seek_help", "anonymity"]

# Baseline logistic model (adjusted RQ1): family history + controls
F_BASE = ("treat ~ famhist + age10 + C(gender3) + C(country4) + remote + tech + selfemp + C(size)")

BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})


# ==========================================================================
# INFRASTRUCTURE
# ==========================================================================
class Reporter:
    """Print to the console and write the same text to results.txt."""

    def __init__(self, path: Path, quiet: bool = False):
        self._f = open(path, "w", encoding="utf-8")
        self._quiet = quiet

    def __call__(self, *args):
        s = " ".join(str(a) for a in args)
        if not self._quiet:
            print(s)
        self._f.write(s + "\n")

    def close(self):
        self._f.close()


@dataclass
class Ctx:
    """State passed between stages."""
    raw: pd.DataFrame
    out: Path
    log: Reporter
    df: pd.DataFrame | None = None      # cleaned data (all 1,259 rows)
    reg: pd.DataFrame | None = None     # regression sample (valid age)
    chi1: float = float("nan")
    v1: float = float("nan")
    res_tab: pd.DataFrame | None = None
    aw: pd.DataFrame | None = None
    kr20: float = float("nan")
    eig: np.ndarray | None = None
    load: pd.Series | None = None
    m5: Any = None


# ==========================================================================
# STATISTICAL HELPERS
# ==========================================================================
def cramers_v(tab: pd.DataFrame) -> float:
    """Cramer's V = sqrt(chi2 / (n * min(r-1, c-1)))."""
    chi2 = st.chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))


def v_label(v: float, k: int = 1) -> str:
    """Cohen (1988) thresholds, scaled by 1/sqrt(min(r-1, c-1)) for larger tables."""
    s, m, l = 0.10 / np.sqrt(k), 0.30 / np.sqrt(k), 0.50 / np.sqrt(k)
    return "negligible" if v < s else "small" if v < m else "medium" if v < l else "large"


def chi_report(ctx: Ctx, var: str, label: str, outcome: str = "treat"):
    """Chi-square test of independence between `var` and the outcome, with Cramer's V."""
    tab = pd.crosstab(ctx.df[var], ctx.df[outcome])
    chi2, p, dof, exp = st.chi2_contingency(tab, correction=False)
    v = cramers_v(tab)
    k = min(tab.shape) - 1
    ctx.log(f"\n--- {label} x treatment ---")
    pct = (tab.div(tab.sum(axis=1), axis=0) * 100).round(1)
    out = tab.copy()
    out.columns = ["No treatment", "Treatment"]
    out["% treated"] = pct[1]
    ctx.log(out.to_string())
    ctx.log(f"chi2({dof}) = {chi2:.2f}, p = {p:.4g}, Cramer's V = {v:.3f} ({v_label(v, k)}); "
            f"min expected count = {exp.min():.1f}")
    return tab, chi2, p, v, exp.min()


def fisher_2x2(ctx: Ctx, table, label: str):
    odds, p = st.fisher_exact(table)
    ctx.log(f"Fisher exact [{label}]: OR = {odds:.2f}, p = {p:.4g}")
    return odds, p


def holm_adjust(p: pd.Series) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    order = p.argsort().values
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1, (m - rank) * p.iloc[idx]))
        adj[idx] = running
    return adj


def or_table(model, keep=None) -> pd.DataFrame:
    """Odds ratios with 95% Wald CI and p-values from a fitted statsmodels Logit."""
    t = pd.DataFrame({"OR": np.exp(model.params), "lo": np.exp(model.conf_int()[0]),
                      "hi": np.exp(model.conf_int()[1]), "p": model.pvalues})
    return t if keep is None else t.loc[keep]


def auc_score(y, p) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get average ranks)."""
    y = np.asarray(y)
    r = st.rankdata(np.asarray(p))
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hosmer_lemeshow(y, p, g: int = 10):
    dd = pd.DataFrame({"y": y, "p": p})
    dd["bin"] = pd.qcut(dd.p, g, duplicates="drop")
    grp = dd.groupby("bin", observed=True).agg(n=("y", "size"), o=("y", "sum"), e=("p", "sum"))
    hl = (((grp.o - grp.e) ** 2) / (grp.e * (1 - grp.e / grp.n))).sum()
    return hl, st.chi2.sf(hl, len(grp) - 2), grp


def max_vif(model) -> float:
    X = model.model.exog
    return max(variance_inflation_factor(X, i) for i in range(1, X.shape[1]))


def wilson(k, n):
    """95% Wilson confidence interval for a proportion, in percent."""
    lo, hi = proportion_confint(k, n, method="wilson")
    return lo * 100, hi * 100


# ---- measurement helpers ---------------------------------------------------
def bartlett_sphericity(X) -> tuple[float, float]:
    """Bartlett's test that the correlation matrix is an identity matrix."""
    X = np.asarray(X, float)
    n, p = X.shape
    R = np.corrcoef(X, rowvar=False)
    chi2 = -np.log(np.linalg.det(R)) * (n - 1 - (2 * p + 5) / 6)
    return chi2, st.chi2.sf(chi2, p * (p - 1) / 2)


def kmo_overall(X) -> float:
    """Kaiser-Meyer-Olkin measure of sampling adequacy (overall)."""
    R = np.corrcoef(np.asarray(X, float), rowvar=False)
    Rinv = np.linalg.inv(R)
    d = np.sqrt(np.outer(np.diag(Rinv), np.diag(Rinv)))
    P = -Rinv / d                                   # partial correlations
    off = ~np.eye(len(R), dtype=bool)
    r2, p2 = (R[off] ** 2).sum(), (P[off] ** 2).sum()
    return float(r2 / (r2 + p2))


def tetrachoric(x, y) -> float:
    """Cosine-pi approximation r = cos(pi / (1 + sqrt(OR))) with a 0.5 continuity correction."""
    t = pd.crosstab(x, y).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values + 0.5
    orr = (t[0, 0] * t[1, 1]) / (t[0, 1] * t[1, 0])
    return float(np.cos(np.pi / (1 + np.sqrt(orr))))


def paf(Rm, nf: int, iters: int = 500, tol: float = 1e-8):
    """Principal-axis factoring on a correlation matrix."""
    Rm = np.asarray(Rm, float)
    h = 1 - 1 / np.diag(np.linalg.inv(Rm))          # initial communalities (SMC)
    for _ in range(iters):
        Rr = Rm.copy()
        np.fill_diagonal(Rr, h)
        w, v = np.linalg.eigh(Rr)
        idx = np.argsort(w)[::-1][:nf]
        L = v[:, idx] * np.sqrt(np.clip(w[idx], 0, None))
        h_new = (L ** 2).sum(axis=1)
        if np.max(np.abs(h_new - h)) < tol:
            break
        h = h_new
    return L, h


def varimax(L, iters: int = 100, tol: float = 1e-6):
    p, nf = L.shape
    Rot = np.eye(nf)
    d = 0
    for _ in range(iters):
        Lr = L @ Rot
        u, s_, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(axis=0)) / p))
        Rot = u @ vt
        if s_.sum() - d < tol:
            break
        d = s_.sum()
    return L @ Rot


# ==========================================================================
# STAGE 1: CLEANING
# ==========================================================================
def recode_gender(x) -> str:
    """Free-text gender (40+ spellings) -> Male / Female / Other."""
    g = str(x).strip().lower()
    male = {"male", "m", "make", "man", "cis male", "male-ish", "maile", "mal", "male (cis)",
            "cis man", "msle", "mail", "malr", "guy (-ish) ^_^", "male leaning androgynous",
            "ostensibly male, unsure what that really means"}
    female = {"female", "f", "woman", "female (trans)", "trans-female", "cis female", "femake",
              "female (cis)", "femail", "cis-female/femme", "trans woman"}
    if g in male:
        return "Male"
    if g in female:
        return "Female"
    return "Other"


def clean_data(ctx: Ctx) -> None:
    log, raw = ctx.log, ctx.raw
    df = raw.copy()
    log("=== 1. DATA CLEANING ===")
    log(f"Raw rows: {len(df)}")

    # Age: implausible values (negative, < 18, > 75, 99999999999) -> missing
    bad_age = ~df["Age"].between(*AGE_RANGE)
    log(f"Implausible ages set to missing: {bad_age.sum()} -> {sorted(df.loc[bad_age, 'Age'].tolist())}")
    df.loc[bad_age, "Age"] = np.nan

    df["gender3"] = df["Gender"].map(recode_gender)
    log("Gender recoded:", df["gender3"].value_counts().to_dict())

    df["country4"] = np.where(df["Country"].isin(COUNTRY_LEVELS[:3]), df["Country"], "Other")

    # Binary variables (the 18 missing self_employed answers are coded "not self-employed")
    df["treat"] = (df["treatment"] == "Yes").astype(int)
    df["famhist"] = (df["family_history"] == "Yes").astype(int)
    df["remote"] = (df["remote_work"] == "Yes").astype(int)
    df["tech"] = (df["tech_company"] == "Yes").astype(int)
    df["selfemp"] = (df["self_employed"] == "Yes").astype(int)
    df["size"] = df["no_employees"]

    # Per-item indicators and 6-item indices
    for k, v in SUPPORTIVE.items():
        df[k + "_yes"] = df[k].isin(v).astype(int)
        df[k + "_dk"] = df[k].isin(UNAWARE).astype(int)
    df["support_idx"] = df[[k + "_yes" for k in SUPPORT]].sum(axis=1)   # 0-6 supportive answers
    df["unaware_idx"] = df[[k + "_dk" for k in SUPPORT]].sum(axis=1)    # 0-6 "don't know" answers

    # Refined RQ2 variables: awareness / presence counts over the four policy items + knowledge item
    df["n_yes"] = sum((df[v] == "Yes").astype(int) for v in POLICY_ITEMS)
    df["n_no"] = sum((df[v] == "No").astype(int) for v in POLICY_ITEMS)
    df["n_aware"] = df.n_yes + df.n_no
    df["knows_care"] = (df["care_options"] == "Yes").astype(int)

    log(f"Self-employed missing (coded as not self-employed): {raw['self_employed'].isna().sum()}")
    log(f"Exact duplicate responses (ignoring timestamp): "
        f"{raw.drop(columns='Timestamp').duplicated().sum()} (kept)")
    log(f"Rows with valid age (used in regression): {df['Age'].notna().sum()}")

    # Regression sample: rows with a valid age, with ordered categoricals
    reg = df.dropna(subset=["Age"]).copy()
    reg["age10"] = reg["Age"] / 10
    reg["gender3"] = pd.Categorical(reg["gender3"], GENDER_LEVELS)
    reg["country4"] = pd.Categorical(reg["country4"], COUNTRY_LEVELS)
    reg["size"] = pd.Categorical(reg["size"], SIZE_LEVELS)

    df.to_csv(ctx.out / "cleaned_survey.csv", index=False)
    ctx.df, ctx.reg = df, reg


# ==========================================================================
# STAGE 2: DESCRIPTIVES
# ==========================================================================
def describe(ctx: Ctx) -> None:
    df, log = ctx.df, ctx.log
    log("\n=== 2. DESCRIPTIVE STATISTICS ===")
    log(f"n = {len(df)}; treatment-seeking: {df.treat.mean():.1%}; family history: {df.famhist.mean():.1%}")
    log(f"Age: mean {df.Age.mean():.1f}, SD {df.Age.std():.1f}, median {df.Age.median():.0f} "
        f"(range {df.Age.min():.0f}-{df.Age.max():.0f})")
    log("Gender:", (df.gender3.value_counts(normalize=True) * 100).round(1).to_dict())
    log("Country:", (df.country4.value_counts(normalize=True) * 100).round(1).to_dict())
    log("Remote work: %.1f%% | Tech company: %.1f%% | Self-employed: %.1f%%" %
        (df.remote.mean() * 100, df.tech.mean() * 100, df.selfemp.mean() * 100))
    log("Company size (%):", (df["size"].value_counts(normalize=True) * 100).round(1).to_dict())
    log("Counts: female", int((df.gender3 == "Female").sum()), "| male", int((df.gender3 == "Male").sum()),
        "| other", int((df.gender3 == "Other").sum()), "| US", int((df.country4 == "United States").sum()),
        "| UK", int((df.country4 == "United Kingdom").sum()), "| Canada", int((df.country4 == "Canada").sum()),
        "| other countries", int((df.country4 == "Other").sum()))
    log("Support index (number of supportive answers, 0-6):",
        df.support_idx.value_counts().sort_index().to_dict())


# ==========================================================================
# STAGE 3: RQ1  (family history x treatment)
# ==========================================================================
def analyse_rq1(ctx: Ctx) -> None:
    df, log = ctx.df, ctx.log
    log("\n=== 3. RQ1: FAMILY HISTORY AND TREATMENT-SEEKING ===")
    _, ctx.chi1, _, ctx.v1, _ = chi_report(ctx, "family_history", "Family history")
    t = pd.crosstab(df["famhist"], df["treat"]).loc[[1, 0], [1, 0]]   # rows FH yes/no, cols treated yes/no
    a, b, c, d = t.values.ravel()
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    log(f"Crude OR = {or_:.2f}  (95% CI {np.exp(np.log(or_) - 1.96 * se):.2f}-{np.exp(np.log(or_) + 1.96 * se):.2f})")
    fisher_2x2(ctx, t.values, "family history x treatment")

    log("\nStratified by gender (is the association consistent?):")
    for g, sub in df.groupby("gender3"):
        tt = pd.crosstab(sub.famhist, sub.treat)
        if tt.shape == (2, 2):
            odds, p = st.fisher_exact(tt.loc[[1, 0], [1, 0]].values)
            log(f"  {g:6s} n={len(sub):4d}  % treated FH=Yes {sub[sub.famhist == 1].treat.mean():.1%} "
                f"vs FH=No {sub[sub.famhist == 0].treat.mean():.1%}  Fisher OR={odds:.2f}, p={p:.3g}")


# ==========================================================================
# STAGE 4: MEASUREMENT  (Family A: is "workplace support" one construct?)
# ==========================================================================
def analyse_measurement(ctx: Ctx) -> None:
    df, log = ctx.df, ctx.log
    yes_cols = [k + "_yes" for k in SUPPORT]
    log("\n=== 4. MEASUREMENT: IS 'WORKPLACE SUPPORT' ONE CONSTRUCT? ===")
    X = df[yes_cols]
    k = X.shape[1]

    # KR-20 (Cronbach's alpha for binary items) and corrected item-total correlations
    pq = (X.mean() * (1 - X.mean())).sum()
    ctx.kr20 = (k / (k - 1)) * (1 - pq / X.sum(axis=1).var(ddof=1))
    log(f"KR-20 reliability (6 binary 'supportive' items): {ctx.kr20:.3f}")
    tot = X.sum(axis=1)
    log("Corrected item-total correlations:")
    for c in yes_cols:
        r = np.corrcoef(X[c], tot - X[c])[0, 1]
        a_drop = ((k - 1) / (k - 2)) * (1 - (pq - X[c].mean() * (1 - X[c].mean())) / (tot - X[c]).var(ddof=1))
        log(f"  {c:22s} r_it = {r:.3f}  | alpha if dropped = {a_drop:.3f}")

    # Tetrachoric correlations -> sampling adequacy -> EFA
    R = pd.DataFrame(np.eye(k), index=yes_cols, columns=yes_cols)
    for i, ci in enumerate(yes_cols):
        for j, cj in enumerate(yes_cols):
            if i < j:
                R.loc[ci, cj] = R.loc[cj, ci] = tetrachoric(X[ci], X[cj])
    log("\nTetrachoric correlation matrix (approx.):\n" + R.round(2).to_string())
    chi_b, p_b = bartlett_sphericity(X)
    log(f"Bartlett's test: chi2 = {chi_b:.1f}, p = {p_b:.3g}; KMO = {kmo_overall(X):.3f}")
    ctx.eig = np.sort(np.linalg.eigvalsh(R.values))[::-1]
    log("Eigenvalues of tetrachoric matrix:", np.round(ctx.eig, 2).tolist())

    L1, _ = paf(R.values, 1)
    L1 = L1 * np.sign(L1.sum())
    ctx.load = pd.Series(L1[:, 0], index=yes_cols)
    log("One-factor PAF loadings:\n" + ctx.load.round(2).to_string())
    log(f"Variance explained by factor 1: {(L1 ** 2).sum() / k:.1%}")
    L2, _ = paf(R.values, 2)
    L2v = varimax(L2)
    L2v = L2v * np.sign(L2v.sum(axis=0))
    log("Two-factor PAF (varimax) loadings:\n" +
        pd.DataFrame(L2v, index=yes_cols, columns=["F1", "F2"]).round(2).to_string())
    log("Interpretation: F1 = employer provision/communication items; F2 = leave (and anonymity).")


# ==========================================================================
# STAGE 5: RQ2 item-level tests
# ==========================================================================
def analyse_rq2_items(ctx: Ctx) -> None:
    df, log = ctx.df, ctx.log
    log("\n=== 5. RQ2: WORKPLACE SUPPORT AND TREATMENT-SEEKING ===")
    rows = []
    for var, lab in SUPPORT.items():
        _, chi2, p, v, mine = chi_report(ctx, var, lab)
        # Fisher on the 2x2 contrast Yes vs No (DK excluded): sensitivity check / sparse cells
        yes_lab = SUPPORTIVE[var]
        no_lab = ["No"] if var != "leave" else ["Somewhat difficult", "Very difficult"]
        sub = df[df[var].isin(yes_lab + no_lab)]
        t2 = pd.crosstab(sub[var].isin(yes_lab).astype(int), sub["treat"]).loc[[1, 0], [1, 0]]
        odds, pf = st.fisher_exact(t2.values)
        log(f"Fisher exact (Yes vs No only, DK excluded): OR = {odds:.2f}, p = {pf:.4g}")
        rows.append(dict(item=var, label=lab, chi2=chi2, p=p, V=v, min_expected=mine,
                         OR_yes_vs_no=odds, p_fisher=pf))
    res = pd.DataFrame(rows)
    res["p_holm"] = holm_adjust(res["p"])                     # Holm across the 6 tests
    log("\nSummary of RQ2 item tests (Holm-adjusted across 6 tests):")
    log(res.round(4).to_string(index=False))
    res.to_csv(ctx.out / "rq2_tests.csv", index=False)
    ctx.res_tab = res

    chi_report(ctx, "support_idx", "Support index (0-6)")
    rho, prho = st.spearmanr(df.support_idx, df.treat)
    log(f"Spearman correlation support index vs treatment: rho = {rho:.3f}, p = {prho:.3g}")
    rho2, p2 = st.spearmanr(df.unaware_idx, df.treat)
    log(f"Spearman correlation 'don't know' count vs treatment: rho = {rho2:.3f}, p = {p2:.3g}")


# ==========================================================================
# STAGE 6: logistic regression M0-M3 and diagnostics
# ==========================================================================
def fit_models(ctx: Ctx) -> None:
    log, d = ctx.log, ctx.reg
    log("\n=== 6. LOGISTIC REGRESSION (outcome: treatment = 1) ===")
    m0 = smf.logit(F_BASE, d).fit(disp=0)
    m1 = smf.logit(F_BASE + " + support_idx", d).fit(disp=0)
    m2 = smf.logit(F_BASE + " + support_idx + unaware_idx", d).fit(disp=0)

    for name, m in [("M0 baseline (RQ1 adjusted)", m0), ("M1 + support index", m1),
                    ("M2 + support & unawareness", m2)]:
        log(f"\n{name}: n={int(m.nobs)}, pseudo-R2 (McFadden) = {m.prsquared:.3f}, AIC = {m.aic:.1f}, "
            f"AUC = {auc_score(d.treat, m.predict(d)):.3f}")
        log(or_table(m).round(3).to_string())

    lr = 2 * (m1.llf - m0.llf)
    log(f"\nLR test M1 vs M0 (support index): chi2(1) = {lr:.2f}, p = {st.chi2.sf(lr, 1):.4g}")
    lr2 = 2 * (m2.llf - m1.llf)
    log(f"LR test M2 vs M1 (unawareness): chi2(1) = {lr2:.2f}, p = {st.chi2.sf(lr2, 1):.4g}")

    # M3: each item as its own factor (reference = 'No')
    f_items = (F_BASE + " + " + " + ".join(f"C({k}, Treatment('No'))" for k in
                                           ["benefits", "care_options", "wellness_program", "seek_help", "anonymity"])
               + " + C(leave)")
    mi = smf.logit(f_items, d).fit(disp=0)
    log("\nM3 item-level model (reference = 'No' for each item):")
    log(or_table(mi).round(3).to_string())

    # Diagnostics for M1
    X = m1.model.exog
    vif = pd.Series([variance_inflation_factor(X, i) for i in range(1, X.shape[1])],
                    index=m1.model.exog_names[1:])
    log("\nVIF (M1, intercept excluded):\n" + vif.round(2).to_string())
    hl, php, _ = hosmer_lemeshow(d.treat, m1.predict(d))
    log(f"\nHosmer-Lemeshow (M1): chi2 = {hl:.2f}, p = {php:.3f}")

    # Robustness: employees only (exclude self-employed)
    d_emp = d[d.selfemp == 0]
    m_r = smf.logit(F_BASE.replace(" + selfemp", "") + " + support_idx", d_emp).fit(disp=0)
    log(f"\nRobustness (employees only, n={int(m_r.nobs)}): famhist OR = {np.exp(m_r.params['famhist']):.2f}, "
        f"support_idx OR = {np.exp(m_r.params['support_idx']):.2f} (p={m_r.pvalues['support_idx']:.3g})")


# ==========================================================================
# STAGE 7: refined RQ2 -- awareness vs presence (M4, M5)
#   RQ2a  Do employees who know their employer's policies seek treatment more often?
#   RQ2b  Among those who know, does a policy that exists (Yes vs No) matter?
#   Excluded: 'leave' (not a yes/no policy; answered with hindsight by people who used it) and
#   'care_options' (OSMI wording: "Do you know the options for mental health care your employer
#   provides?" -> a KNOWLEDGE item), modelled separately as knows_care.
#   !! Verify the item wording against the OSMI codebook before final submission.
# ==========================================================================
def analyse_awareness(ctx: Ctx) -> None:
    df, d2, log = ctx.df, ctx.reg, ctx.log
    log("\n=== 6b. REFINED RQ2: AWARENESS vs PRESENCE (4 policy items) ===")
    rows = []
    for v in POLICY_ITEMS:
        aware = (~df[v].isin(UNAWARE)).astype(int)
        chi2a, pa, _, _ = st.chi2_contingency(pd.crosstab(aware, df.treat), correction=False)
        sub = df[df[v].isin(["Yes", "No"])]
        tp = pd.crosstab((sub[v] == "Yes").astype(int), sub.treat).loc[[1, 0], [1, 0]]
        orp, pfp = st.fisher_exact(tp.values)
        chi2p = st.chi2_contingency(tp, correction=False)[0]
        rows.append(dict(item=v, pct_aware=aware.mean() * 100,
                         treat_aware=df.treat[aware == 1].mean() * 100,
                         treat_unaware=df.treat[aware == 0].mean() * 100,
                         V_awareness=np.sqrt(chi2a / len(df)), p_awareness=pa,
                         n_known=len(sub), treat_yes=sub.treat[sub[v] == "Yes"].mean() * 100,
                         treat_no=sub.treat[sub[v] == "No"].mean() * 100,
                         V_presence=np.sqrt(chi2p / len(sub)), OR_presence=orp, p_presence_fisher=pfp))
    ctx.aw = pd.DataFrame(rows)
    log(ctx.aw.round(3).to_string(index=False))
    ctx.aw.to_csv(ctx.out / "rq2_awareness_vs_presence.csv", index=False)

    m4 = smf.logit(F_BASE + " + n_aware + n_yes", d2).fit(disp=0)
    m5 = smf.logit(F_BASE + " + n_aware + n_yes + knows_care", d2).fit(disp=0)
    ctx.m5 = m5
    log("\nM5: M4 + knows_care (care_options == 'Yes')")
    log(or_table(m5, ["famhist", "n_aware", "n_yes", "knows_care"]).round(3).to_string())
    lr = 2 * (m5.llf - m4.llf)
    log(f"LR test knows_care: chi2(1) = {lr:.2f}, p = {st.chi2.sf(lr, 1):.3g}")

    # Joint test: do n_aware and n_yes add anything once knows_care is in the model?
    m_kc = smf.logit(F_BASE + " + knows_care", d2).fit(disp=0)
    lrj = 2 * (m5.llf - m_kc.llf)
    log(f"Joint LR test (n_aware + n_yes | knows_care): chi2(2) = {lrj:.2f}, p = {st.chi2.sf(lrj, 2):.3g}")
    log(f"M_kc (knows_care only): knows_care OR = {np.exp(m_kc.params['knows_care']):.2f}, AIC = {m_kc.aic:.1f}")
    log(f"Corr(n_aware,n_yes) = {df.n_aware.corr(df.n_yes):.2f}; "
        f"Corr(n_aware,knows_care) = {d2.n_aware.corr(d2.knows_care):.2f}; "
        f"Corr(n_yes,knows_care) = {d2.n_yes.corr(d2.knows_care):.2f}")

    log("\nM4: n_aware = 'No' vs \"Don't know\" per item ; n_yes = extra effect of 'Yes' vs 'No' per item")
    log(or_table(m4, ["famhist", "n_aware", "n_yes"]).round(3).to_string())
    for nm, m in [("M4", m4), ("M5", m5)]:
        hl, php, _ = hosmer_lemeshow(d2.treat, m.predict(d2))
        log(f"{nm}: n={int(m.nobs)}, McFadden R2={m.prsquared:.3f}, AIC={m.aic:.1f}, "
            f"AUC={auc_score(d2.treat, m.predict(d2)):.3f}, Hosmer-Lemeshow chi2={hl:.2f} (p={php:.3f})")
    keep = ["C(gender3)[T.Female]", "age10"]
    log("Selected M4 covariates:\n" + or_table(m4, keep).round(3).to_string())
    log("Selected M5 covariates:\n" + or_table(m5, keep).round(3).to_string())
    log("Max VIF (M5):", round(max_vif(m5), 2))
    log(f"Mean number of policies known (0-4): treated {df[df.treat == 1].n_aware.mean():.2f} "
        f"vs not treated {df[df.treat == 0].n_aware.mean():.2f}")


# ==========================================================================
# STAGE 8: FIGURES
# ==========================================================================
def fig_rq1(ctx: Ctx):
    df = ctx.df
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for i, val in enumerate([0, 1]):
        s = df[df.famhist == val]
        pct = s.treat.mean() * 100
        lo, hi = wilson(s.treat.sum(), len(s))
        ax.bar(i, pct, color=[GREY, BLUE][i], width=0.6)
        ax.errorbar(i, pct, yerr=[[pct - lo], [hi - pct]], color="black", capsize=4)
        ax.text(i, hi + 2, f"{pct:.0f}%\n(n={len(s)})", ha="center", fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No family\nhistory", "Family\nhistory"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("% who sought treatment")
    ax.set_title(f"RQ1: Treatment-seeking by family history\n$\\chi^2$ = {ctx.chi1:.1f}, p < .001, "
                 f"Cramér's V = {ctx.v1:.2f}", fontsize=10)
    plt.tight_layout()
    plt.savefig(ctx.out / "fig1_rq1_family_history.png")
    plt.close()


def fig_items(ctx: Ctx):
    df = ctx.df
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4), sharey=False)
    colors = {"Yes": BLUE, "No": GREY, "Don't know": ORANGE, "Not sure": ORANGE}
    for ax, (var, lab) in zip(axes.ravel(), SUPPORT.items()):
        order_ = (["Very easy", "Somewhat easy", "Somewhat difficult", "Very difficult", "Don't know"]
                  if var == "leave" else ["Yes", "No", "Don't know" if var != "care_options" else "Not sure"])
        for i, lv in enumerate(order_):
            s = df[df[var] == lv]
            pct = s.treat.mean() * 100
            lo, hi = wilson(s.treat.sum(), len(s))
            ax.errorbar(pct, i, xerr=[[pct - lo], [hi - pct]], fmt="o", color=colors.get(lv, BLUE), capsize=3)
            ax.text(94, i, f"n={len(s)}", va="center", ha="right", fontsize=8, color=GREY)
        ax.set_yticks(range(len(order_)))
        ax.set_yticklabels(order_)
        ax.invert_yaxis()
        ax.axvline(df.treat.mean() * 100, color="k", ls=":", lw=0.8)
        ax.set_xlim(20, 95)
        r = ctx.res_tab[ctx.res_tab["item"] == var].iloc[0]
        ptxt = "< .001" if r.p_holm < 0.001 else f"= {r.p_holm:.3f}"
        ax.set_title(f"{lab}\nV = {r.V:.2f}, Holm p {ptxt}", fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("% who sought treatment (95% CI)")
    fig.suptitle("RQ2: Treatment-seeking by workplace support item (dotted line = overall rate)", fontsize=11)
    plt.tight_layout()
    plt.savefig(ctx.out / "fig2_rq2_support_items.png")
    plt.close()


def fig_dose(ctx: Ctx):
    df = ctx.df
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, col, ttl in [(axes[0], "support_idx", "Number of supportive answers (0-6)"),
                         (axes[1], "unaware_idx", "Number of \"don't know\" answers (0-6)")]:
        g = df.groupby(col).treat.agg(["sum", "count"])
        pct = g["sum"] / g["count"] * 100
        ci = np.array([wilson(k, n) for k, n in zip(g["sum"], g["count"])])
        ax.errorbar(g.index, pct, yerr=[pct - ci[:, 0], ci[:, 1] - pct], fmt="o-", color=BLUE, capsize=3)
        for x, n in zip(g.index, g["count"]):
            ax.text(x, 22, f"n={n}", ha="center", fontsize=7, color=GREY)
        ax.set_xlabel(ttl)
        ax.set_ylim(20, 85)
    axes[0].set_ylabel("% who sought treatment (95% CI)")
    fig.suptitle("Dose-response check: composite indices vs treatment-seeking", fontsize=11)
    plt.tight_layout()
    plt.savefig(ctx.out / "fig3_index_dose_response.png")
    plt.close()


def fig_forest(ctx: Ctx):
    labels = {"famhist": "Family history (yes)", "age10": "Age (per 10 yrs)",
              "n_aware": "Policies known (per item)", "n_yes": "Policy present vs absent (per item)",
              "knows_care": "Knows care options (yes)", "remote": "Remote work", "tech": "Tech company",
              "selfemp": "Self-employed", "C(gender3)[T.Female]": "Female (vs male)",
              "C(country4)[T.United Kingdom]": "UK (vs US)", "C(country4)[T.Canada]": "Canada (vs US)",
              "C(country4)[T.Other]": "Other country (vs US)"}
    t = or_table(ctx.m5).drop("Intercept")
    t = t[~t.index.str.contains("size")]
    t = t.drop("C(gender3)[T.Other]")          # n = 14: CI too wide to display / interpret
    t.index = [labels.get(i, i) for i in t.index]
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ypos = np.arange(len(t))
    ax.errorbar(t["OR"], ypos, xerr=[t["OR"] - t["lo"], t["hi"] - t["OR"]], fmt="o", color=BLUE, capsize=3, ms=4)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(ypos)
    ax.set_yticklabels(t.index, fontsize=8.5)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Adjusted odds ratio (log scale, 95% CI)", fontsize=9)
    ax.set_title("Model M5: adjusted odds ratios", fontsize=9)
    plt.tight_layout()
    plt.savefig(ctx.out / "fig4_forest_plot.png")
    plt.close()


def fig_measurement(ctx: Ctx):
    k = len(ctx.eig)
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
    ax[0].plot(range(1, k + 1), ctx.eig, "o-", color=BLUE)
    ax[0].axhline(1, color="k", ls=":", lw=0.8)
    ax[0].set_xlabel("Factor")
    ax[0].set_ylabel("Eigenvalue")
    ax[0].set_title("Scree plot (tetrachoric matrix)", fontsize=10)
    ax[1].barh([SUPPORT[c.replace("_yes", "")][:34] for c in ctx.load.index][::-1], ctx.load.values[::-1], color=BLUE)
    ax[1].set_xlabel("Loading on factor 1")
    ax[1].set_xlim(0, 1)
    ax[1].set_title(f"One-factor loadings (KR-20 = {ctx.kr20:.2f})", fontsize=10)
    plt.tight_layout()
    plt.savefig(ctx.out / "fig5_measurement.png")
    plt.close()


def fig_awareness(ctx: Ctx):
    aw, df = ctx.aw, ctx.df
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    ypos = np.arange(len(POLICY_ITEMS))
    panels = [("treat_unaware", "treat_aware", "RQ2a  Awareness", ORANGE, BLUE, "Does not know", "Knows"),
              ("treat_no", "treat_yes", "RQ2b  Presence (among those who know)", GREY, BLUE,
               "Policy absent", "Policy present")]
    for ax, (a_col, b_col, ttl, ca, cb, la, lb) in zip(axes, panels):
        for y, (_, r) in zip(ypos, aw.iterrows()):
            ax.plot([r[a_col], r[b_col]], [y, y], color="#cbd5e0", zorder=1)
            ax.scatter(r[a_col], y, color=ca, s=45, zorder=2, label=la if y == 0 else None)
            ax.scatter(r[b_col], y, color=cb, s=45, zorder=2, label=lb if y == 0 else None)
        ax.axvline(df.treat.mean() * 100, color="k", ls=":", lw=0.8)
        ax.set_xlim(30, 75)
        ax.set_xlabel("% who sought treatment")
        ax.set_title(ttl, fontsize=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([SUPPORT[v] for v in POLICY_ITEMS], fontsize=8)
    axes[0].invert_yaxis()
    plt.tight_layout()
    plt.savefig(ctx.out / "fig6_awareness_vs_presence.png")
    plt.close()


def make_figures(ctx: Ctx) -> None:
    for fn in (fig_rq1, fig_items, fig_dose, fig_forest, fig_measurement, fig_awareness):
        fn(ctx)


# ==========================================================================
# MAIN
# ==========================================================================
def find_data(path: str) -> Path:
    """Use the given path; fall back to ./survey.csv if the default is missing."""
    p = Path(path)
    if p.exists():
        return p
    if Path("survey.csv").exists():
        return Path("survey.csv")
    sys.exit(f"Data file not found: {path}  (place survey.csv in ./data or pass --data)")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run the full analysis pipeline.")
    ap.add_argument("--data", default="data/survey.csv", help="path to survey.csv (default: data/survey.csv)")
    ap.add_argument("--out", default="output", help="output directory (default: output)")
    ap.add_argument("--paper-figs", default=None, metavar="DIR",
                    help="also copy fig*.png into this directory (e.g. paper/figures)")
    ap.add_argument("--skip-figures", action="store_true", help="do not draw figures")
    ap.add_argument("--quiet", action="store_true", help="write results.txt without printing to the console")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(raw=pd.read_csv(find_data(args.data)), out=out,
              log=Reporter(out / "results.txt", quiet=args.quiet))
    try:
        clean_data(ctx)
        describe(ctx)
        analyse_rq1(ctx)
        analyse_measurement(ctx)
        analyse_rq2_items(ctx)
        fit_models(ctx)
        analyse_awareness(ctx)
        if not args.skip_figures:
            make_figures(ctx)
            if args.paper_figs:
                dest = Path(args.paper_figs)
                dest.mkdir(parents=True, exist_ok=True)
                for f in sorted(out.glob("fig*.png")):
                    shutil.copy(f, dest / f.name)
            ctx.log(f"\nDone. Figures saved in ./{out}")
        else:
            ctx.log("\nDone (figures skipped).")
    finally:
        ctx.log.close()


if __name__ == "__main__":
    main()
