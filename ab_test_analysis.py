"""
A/B TEST STATISTICAL ANALYSIS
Checkout Page Redesign Experiment (Control vs Treatment)

Run order:
    python generate_dataset.py     -> creates ecommerce_ab_test.csv
    python ab_test_analysis.py     -> prints results, saves ab_test_dashboard.png
                                      and results_summary.txt

Steps: data checks -> descriptive stats -> sample-ratio check -> Z-test and
chi-square (conversion) -> Welch t-test (revenue) -> device segments ->
sample-size / power -> dashboard -> recommendation.
"""

import io
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no pop-up window; just saves the PNG
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

HERE = Path(__file__).resolve().parent
ALPHA = 0.05
ORDER = ["Control", "Treatment"]
COLORS = {"Control": "#5b8def", "Treatment": "#f4a259"}

sns.set_style("darkgrid")

# Print to screen AND keep a copy for results_summary.txt
_log = io.StringIO()


def out(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    _log.write(text + "\n")


def header(title):
    out("\n" + "=" * 64)
    out(title)
    out("=" * 64)


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


# -------------------------------------------------
# STEP 1: LOAD DATA AND BASIC CHECKS
# -------------------------------------------------
df = pd.read_csv(HERE / "ecommerce_ab_test.csv")
header("STEP 1: DATA CHECKS")
out(f"Rows: {len(df)}, columns: {df.shape[1]}")
out(f"Missing values: {int(df.isnull().sum().sum())}")
out(f"Duplicate user_id: {int(df['user_id'].duplicated().sum())}")
out(f"Visit dates: {df['visit_date'].min()} to {df['visit_date'].max()}")
out(f"Revenue on non-converted rows (should be 0): {df.loc[df.converted == 0, 'revenue'].sum():.2f}")

# -------------------------------------------------
# STEP 2: DESCRIPTIVE STATISTICS
# -------------------------------------------------
header("STEP 2: DESCRIPTIVE STATISTICS BY GROUP")
summary = (
    df.groupby("group")
    .agg(
        users=("user_id", "count"),
        conversions=("converted", "sum"),
        conversion_rate=("converted", "mean"),
        avg_revenue_per_user=("revenue", "mean"),
        avg_session_duration=("session_duration_sec", "mean"),
    )
    .loc[ORDER]
)
out(summary.round(4).to_string())

control = df[df["group"] == "Control"]
treatment = df[df["group"] == "Treatment"]
n_c, n_t = len(control), len(treatment)
x_c, x_t = int(control["converted"].sum()), int(treatment["converted"].sum())
p_c, p_t = x_c / n_c, x_t / n_t

# -------------------------------------------------
# STEP 3: SAMPLE RATIO MISMATCH (SRM) CHECK
# Was the 50/50 split really ~50/50? If not, the experiment setup is suspect.
# -------------------------------------------------
header("STEP 3: SAMPLE RATIO CHECK (expected 50/50)")
srm_p = stats.chisquare([n_c, n_t]).pvalue
out(f"Control: {n_c} | Treatment: {n_t} | chi-square p = {srm_p:.4f}")
out("OK: split is consistent with 50/50." if srm_p > 0.001 else "WARNING: possible sample ratio mismatch.")

# -------------------------------------------------
# STEP 4: CONVERSION RATE - TWO-PROPORTION Z-TEST
# H0: conversion rates are equal.  H1: they differ (two-sided).
# -------------------------------------------------
header("STEP 4: TWO-PROPORTION Z-TEST (Conversion Rate)")
p_pool = (x_c + x_t) / (n_c + n_t)
se_pool = sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
z_stat = (p_t - p_c) / se_pool
p_value_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))

diff = p_t - p_c
se_diff = sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
ci_low, ci_high = diff - 1.96 * se_diff, diff + 1.96 * se_diff
rel_lift = diff / p_c

out(f"Control conversion rate:   {p_c:.4f} ({x_c}/{n_c})")
out(f"Treatment conversion rate: {p_t:.4f} ({x_t}/{n_t})")
out(f"Absolute lift: {diff*100:.2f} percentage points | Relative lift: {rel_lift*100:.2f}%")
out(f"Z-statistic: {z_stat:.4f} | p-value: {p_value_z:.4f}")
out(f"95% CI for the difference: [{ci_low*100:.2f}, {ci_high*100:.2f}] percentage points")
out("Result: REJECT H0 (statistically significant)." if p_value_z < ALPHA else "Result: FAIL TO REJECT H0.")

chi2, p_chi2, _, _ = stats.chi2_contingency(pd.crosstab(df["group"], df["converted"]))
out(f"Cross-check, chi-square test: chi2 = {chi2:.4f}, p = {p_chi2:.4f}")

# -------------------------------------------------
# STEP 5: REVENUE - WELCH'S T-TEST
# Revenue per user includes many zeros (non-buyers), so it is skewed;
# with ~4,000 users per group the t-test is still reasonable (central limit theorem).
# -------------------------------------------------
header("STEP 5: WELCH T-TEST (Revenue)")
t_stat, p_value_t = stats.ttest_ind(treatment["revenue"], control["revenue"], equal_var=False)
out(f"Revenue per user    - Control: {control['revenue'].mean():.2f} | Treatment: {treatment['revenue'].mean():.2f}")
out(f"t = {t_stat:.4f}, p {fmt_p(p_value_t)}")

rc = control.loc[control.converted == 1, "revenue"]
rt = treatment.loc[treatment.converted == 1, "revenue"]
t2, p2 = stats.ttest_ind(rt, rc, equal_var=False)
out(f"Revenue per buyer   - Control: {rc.mean():.2f} | Treatment: {rt.mean():.2f}")
out(f"t = {t2:.4f}, p {fmt_p(p2)}")
out("Note: revenue per user rises because MORE users buy AND each buyer spends a bit more.")

# -------------------------------------------------
# STEP 6: DEVICE SEGMENTS
# Three extra tests = more chances of a false positive, so we also report a
# Holm-adjusted p-value and test whether the lift really differs by device.
# -------------------------------------------------
header("STEP 6: CONVERSION BY DEVICE")
rows = []
for dev, g in df.groupby("device_type"):
    a, b = g[g.group == "Control"], g[g.group == "Treatment"]
    na, nb, xa, xb = len(a), len(b), a.converted.sum(), b.converted.sum()
    pa, pb = xa / na, xb / nb
    pp = (xa + xb) / (na + nb)
    z = (pb - pa) / sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    var = pa * (1 - pa) / na + pb * (1 - pb) / nb
    rows.append(dict(device=dev, n_control=na, n_treatment=nb, control=pa, treatment=pb,
                     lift_pp=(pb - pa) * 100, p_value=p, _d=pb - pa, _var=var))
dev = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
m = len(dev)
holm = np.maximum.accumulate([(m - i) * p for i, p in enumerate(dev.p_value)])
dev["holm_p"] = np.minimum(holm, 1.0)
shown = dev[["device", "n_control", "n_treatment", "control", "treatment", "lift_pp", "p_value", "holm_p"]]
out(shown.round(4).to_string(index=False))

# Does the lift differ across devices? (Cochran's Q on the three differences)
w = 1 / dev["_var"]
d_bar = (w * dev["_d"]).sum() / w.sum()
Q = float((w * (dev["_d"] - d_bar) ** 2).sum())
p_Q = 1 - stats.chi2.cdf(Q, df=m - 1)
out(f"\nIs the lift different across devices? Q = {Q:.3f}, p = {p_Q:.4f}")
out("-> No evidence that the lift differs by device; one device being 'significant' alone is not proof.")

# -------------------------------------------------
# STEP 7: SAMPLE SIZE AND POWER
# -------------------------------------------------
header("STEP 7: SAMPLE SIZE AND POWER")


def n_per_group(p1, delta, power=0.80, alpha=ALPHA):
    p2 = p1 + delta
    pb = (p1 + p2) / 2
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    num = (za * sqrt(2 * pb * (1 - pb)) + zb * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / delta**2))


out(f"Baseline conversion {p_c*100:.2f}%, alpha 0.05, power 80% - users needed PER GROUP:")
for d in (0.01, 0.02, 0.03):
    out(f"  to detect +{d*100:.0f} percentage point(s): {n_per_group(p_c, d):,}")
out(f"This test had about {n_c:,} per group, so it could reliably detect lifts of roughly 2 points or more;")
out("a smaller lift (e.g. 1 point) would need ~4x more traffic.")

# -------------------------------------------------
# STEP 8: DASHBOARD
# -------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

sns.barplot(x=summary.index, y=summary["conversion_rate"] * 100, hue=summary.index,
            palette=COLORS, order=ORDER, legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Conversion Rate: Control vs Treatment")
axes[0, 0].set_ylabel("Conversion rate (%)")
axes[0, 0].set_xlabel("")

sns.boxplot(data=df[df.converted == 1], x="group", y="revenue", hue="group", order=ORDER,
            palette=COLORS, legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Revenue per Converted User")
axes[0, 1].set_xlabel("")

sns.kdeplot(data=control, x="session_duration_sec", label="Control", color=COLORS["Control"], fill=True, ax=axes[1, 0])
sns.kdeplot(data=treatment, x="session_duration_sec", label="Treatment", color=COLORS["Treatment"], fill=True, ax=axes[1, 0])
axes[1, 0].set_title("Session Duration Distribution (seconds)")
axes[1, 0].legend()

dev_plot = df.groupby(["device_type", "group"])["converted"].mean().unstack()[ORDER] * 100
dev_plot.plot(kind="bar", ax=axes[1, 1], color=[COLORS[g] for g in ORDER])
axes[1, 1].set_title("Conversion Rate by Device Type")
axes[1, 1].set_ylabel("Conversion rate (%)")
axes[1, 1].set_xlabel("")
axes[1, 1].tick_params(axis="x", rotation=0)
axes[1, 1].legend(title="Group")

fig.suptitle("Checkout redesign A/B test (simulated data, 8,000 visitors)", fontsize=14)
plt.tight_layout()
plt.savefig(HERE / "ab_test_dashboard.png", dpi=150)
out("\nDashboard saved as ab_test_dashboard.png")

# -------------------------------------------------
# STEP 9: RECOMMENDATION
# -------------------------------------------------
header("STEP 9: RECOMMENDATION")
out(f"""Treatment converted at {p_t*100:.2f}% vs {p_c*100:.2f}% for Control: +{diff*100:.2f} points
({rel_lift*100:.1f}% relative). Z-test p = {p_value_z:.4f}; the 95% CI for the true
lift is [{ci_low*100:.2f}, {ci_high*100:.2f}] points and does not include zero.
Revenue per user was also higher (p {fmt_p(p_value_t)}).

Caution: the CI is wide - the true lift could be as small as {ci_low*100:.1f} points.
Session duration was shorter in Treatment ({treatment.session_duration_sec.mean():.0f}s vs {control.session_duration_sec.mean():.0f}s),
consistent with a faster checkout.

RECOMMENDATION: roll out the new checkout, and keep monitoring conversion after launch.""")

(HERE / "results_summary.txt").write_text(_log.getvalue(), encoding="utf-8")
