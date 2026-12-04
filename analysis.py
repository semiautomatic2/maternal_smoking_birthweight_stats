"""
Case 1: Does maternal smoking relate to birth weight?
Two-group comparison: Table 1, assumption checks, Welch t-test / Mann-Whitney,
effect size, chi-square for low birth weight, adjusted regression models.

Data: MASS::birthwt (Baystate Medical Center, 1986), 189 births, open data.
Run: python analysis.py   (needs internet to download the open dataset)
"""

import matplotlib
matplotlib.use("Agg")


# ---------- 1. Load and prepare data ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pingouin as pg
from pathlib import Path

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.1)

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "master/csv/MASS/birthwt.csv")
df = pd.read_csv(URL).drop(columns="rownames")
df["smoke_grp"] = df["smoke"].map({0: "Non-smoker", 1: "Smoker"})
df["race"] = df["race"].map({1: "White", 2: "Black", 3: "Other"})
assert df.isna().sum().sum() == 0, "unexpected missing values"

ns, s = df[df.smoke == 0], df[df.smoke == 1]
print(f"N = {len(df)}; non-smokers = {len(ns)}, smokers = {len(s)}")


# ---------- 2. Table 1: group characteristics ----------

def mean_sd(x): return f"{x.mean():.1f} ± {x.std():.1f}"
def med_iqr(x): return f"{x.median():.0f} [{x.quantile(.25):.0f}; {x.quantile(.75):.0f}]"
def n_pct(x, v): return f"{(x == v).sum()} ({(x == v).mean()*100:.1f}%)"

rows = []
for var, label in [("bwt", "Birth weight, g"), ("age", "Mother's age, years"),
                   ("lwt", "Mother's weight at last menstrual period, lb")]:
    p_mw = stats.mannwhitneyu(ns[var], s[var]).pvalue
    rows.append([label + " (mean ± SD)", mean_sd(ns[var]), mean_sd(s[var]), mean_sd(df[var]), fmt_p(p_mw)])
    rows.append([label + " (median [IQR])", med_iqr(ns[var]), med_iqr(s[var]), med_iqr(df[var]), ""])
for var, label, val in [("low", "Low birth weight (<2500 g)", 1),
                        ("ht", "History of hypertension", 1),
                        ("ui", "Uterine irritability", 1)]:
    p = stats.fisher_exact(pd.crosstab(df.smoke, df[var]))[1]
    rows.append([label + ", n (%)", n_pct(ns[var], val), n_pct(s[var], val), n_pct(df[var], val), fmt_p(p)])
p_race = stats.chi2_contingency(pd.crosstab(df.smoke, df.race))[1]
for r in ["White", "Black", "Other"]:
    rows.append([f"Race: {r}, n (%)", n_pct(ns.race, r), n_pct(s.race, r), n_pct(df.race, r),
                 fmt_p(p_race) if r == "White" else ""])

t1 = pd.DataFrame(rows, columns=["Characteristic", f"Non-smokers (n={len(ns)})",
                                 f"Smokers (n={len(s)})", f"All (n={len(df)})", "p-value"])
t1.to_csv(OUT / "table1.csv", index=False)
(OUT / "table1.md").write_text(t1.to_markdown(index=False))
print(t1.to_string())


# ---------- 3. Assumption checks ----------

for name, g in [("Non-smokers", ns), ("Smokers", s)]:
    w, p = stats.shapiro(g.bwt)
    print(f"Shapiro-Wilk, {name}: W = {w:.3f}, p = {p:.3f}")
lev = stats.levene(ns.bwt, s.bwt)
print(f"Levene (equal variances): W = {lev.statistic:.2f}, p = {lev.pvalue:.3f}")


# ---------- 4. Birth weight: smokers vs non-smokers ----------

tt = pg.ttest(ns.bwt, s.bwt, correction=True)  # Welch
diff = ns.bwt.mean() - s.bwt.mean()
ci = tt["CI95"].iloc[0]
print(f"Mean difference (non-smokers - smokers) = {diff:.0f} g, 95% CI [{ci[0]:.0f}; {ci[1]:.0f}]")
print(f"Welch t-test: t = {tt['T'].iloc[0]:.2f}, df = {tt['dof'].iloc[0]:.1f}, p = {tt['p_val'].iloc[0]:.4f}")
mw = stats.mannwhitneyu(ns.bwt, s.bwt)
print(f"Mann-Whitney U = {mw.statistic:.0f}, p = {mw.pvalue:.4f}")
g_eff = pg.compute_effsize(ns.bwt, s.bwt, eftype="hedges")
print(f"Effect size (Hedges' g) = {g_eff:.2f}")


# ---------- 5. Low birth weight (< 2500 g) ----------

ct = pd.crosstab(df.smoke_grp, df.low)
print(ct.to_string())
print()
chi2, p_chi, _, _ = stats.chi2_contingency(ct)
print(f"Chi-square = {chi2:.2f}, p = {p_chi:.4f}")

# 2x2 table: rows smoker / non-smoker, columns low / not low
tab = np.array([[((df.smoke == 1) & (df.low == 1)).sum(), ((df.smoke == 1) & (df.low == 0)).sum()],
                [((df.smoke == 0) & (df.low == 1)).sum(), ((df.smoke == 0) & (df.low == 0)).sum()]])
t22 = sm.stats.Table2x2(tab)
lo, hi = t22.oddsratio_confint()
print(f"Crude OR (smoker vs non-smoker) = {t22.oddsratio:.2f}, 95% CI [{lo:.2f}; {hi:.2f}]")


# ---------- 6. Adjusted models ----------

RACE = "C(race, Treatment('White'))"

lin = smf.ols(f"bwt ~ smoke + age + lwt + {RACE} + ht + ui", data=df).fit()
b, cl = lin.params["smoke"], lin.conf_int().loc["smoke"]
print("Linear model (birth weight):")
print(f"Smoking effect, adjusted: {b:.0f} g, 95% CI [{cl[0]:.0f}; {cl[1]:.0f}], "
      f"p = {lin.pvalues['smoke']:.4f}; R² = {lin.rsquared:.2f}")

logit = smf.logit(f"low ~ smoke + age + lwt + {RACE} + ht + ui", data=df).fit(disp=0)
ci_l = logit.conf_int()
orr = pd.DataFrame({"OR": np.exp(logit.params), "CI_low": np.exp(ci_l[0]),
                    "CI_high": np.exp(ci_l[1]), "p": logit.pvalues}).drop("Intercept")
orr.index = [i.replace(f"{RACE}[T.", "Race: ").replace("]", "") for i in orr.index]
orr.round(3).to_csv(OUT / "logistic_or.csv")
print("\nLogistic model (low birth weight), odds ratios:")
print(orr.round(3).to_string())


# ---------- 7. Figures ----------

fig, ax = plt.subplots(figsize=(6, 5))
order = ["Non-smoker", "Smoker"]
sns.boxplot(data=df, x="smoke_grp", y="bwt", order=order, width=.5, fliersize=0, ax=ax,
            palette=["#7fb3d5", "#e59866"], hue="smoke_grp", legend=False)
sns.stripplot(data=df, x="smoke_grp", y="bwt", order=order, color="k", alpha=.35, size=3, ax=ax)
ax.axhline(2500, ls="--", color="gray", lw=1)
ax.text(1.45, 2530, "2500 g", ha="right", color="gray", fontsize=9)
ax.set_xlabel("")
ax.set_ylabel("Birth weight, g")
ax.set_title(f"Birth weight by maternal smoking\nWelch p = {tt['p_val'].iloc[0]:.3f}; "
             f"Mann-Whitney p = {mw.pvalue:.3f}")
plt.tight_layout()
plt.savefig(OUT / "fig1_birthweight_boxplot.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
y = np.arange(len(orr))[::-1]
ax.errorbar(orr.OR, y, xerr=[orr.OR - orr.CI_low, orr.CI_high - orr.OR], fmt="o",
            color="#2e4053", capsize=3)
ax.axvline(1, color="gray", ls="--")
ax.set_xscale("log")
ax.set_yticks(y)
ax.set_yticklabels(orr.index)
ax.set_xlabel("Odds ratio (log scale), 95% CI")
ax.set_title("Adjusted odds of low birth weight")
plt.tight_layout()
plt.savefig(OUT / "fig2_logistic_forest.png", dpi=300)
plt.close()


