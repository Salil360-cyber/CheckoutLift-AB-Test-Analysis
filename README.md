# CheckoutLift: A/B Test Analysis of a Checkout Page Redesign

An A/B test analysis in Python: does a redesigned checkout page (fewer steps, new Buy Now button) convert better than the old one? The analysis uses 8,000 **simulated** visitors, split at random into Control (old page) and Treatment (new page).

> **Data note:** the dataset is synthetic. `generate_dataset.py` builds it with a fixed seed, and the Treatment lift is written into that code (11.2% vs 13.8% conversion). The project shows how to run and read an A/B test; the numbers are not from a real company.

> **How this was built:** with AI assistance. AI tools (such as Claude, ChatGPT or Gemini) helped with the code, formulas, data and documentation. Author: Salil Gokhale.

## Problem
A checkout redesign is only worth rolling out if the improvement is real and not random luck. The questions were:
1. Does the new design raise the conversion rate?
2. Does it raise revenue per visitor?
3. Is the result trustworthy: was the split fair, and is the lift consistent across devices?

## Approach
| Step | Method |
|---|---|
| Data checks | Missing values, duplicate users, date range, revenue only on converted rows |
| Fair split | Sample ratio check (chi-square against 50/50) |
| Conversion rate | Two-proportion Z-test, 95% confidence interval for the difference, chi-square test as a cross-check |
| Revenue | Welch's t-test (does not assume equal variance), per user and per buyer |
| Devices | Z-test per device, Holm correction for 3 comparisons, Cochran's Q test for "does the lift differ by device?" |
| Planning | Sample size needed per group to detect a 1, 2 or 3 point lift (80% power, alpha 0.05) |

## Results
| Metric | Control | Treatment | Test result |
|---|---|---|---|
| Visitors | 4,046 | 3,954 | Split OK (p = 0.30) |
| Conversions | 459 | 520 | |
| Conversion rate | 11.34% | 13.15% | +1.81 points (+15.9% relative), Z = 2.47, **p = 0.0137** |
| 95% CI for the lift | | | **+0.37 to +3.24 points** (does not include 0) |
| Chi-square cross-check | | | p = 0.0150 |
| Revenue per visitor | 5.94 | 7.75 | t = 4.20, **p < 0.001** |
| Revenue per buyer | 52.34 | 58.95 | t = 6.01, p < 0.001 |
| Avg session time | 239 s | 211 s | Treatment checkout is faster |

By device, conversion lift in points: Desktop +3.23 (p = 0.008, 0.025 after Holm correction), Tablet +1.84 (p = 0.38), Mobile +0.86 (p = 0.40). The test for "does the lift differ by device?" gave p = 0.33, so there is no evidence that the redesign works better on one device. Mobile has about 54% of the traffic, so it deserves watching.

**Recommendation:** roll out the new checkout, and keep monitoring conversion after launch.

![Dashboard](ab_test_dashboard.png)

## Limitations
- The data is simulated, so the conclusion only holds inside this exercise.
- The confidence interval is wide. The true lift could be as small as about 0.4 points.
- With about 4,000 users per group, the test can reliably detect a lift of roughly 2 points or more. Detecting a 1 point lift would need about 16,400 users per group.
- Revenue has no currency in the data, so it is shown as plain numbers.
- A real experiment would also check novelty effects and run for full weeks.

## How to run
```bash
pip install -r requirements.txt
python generate_dataset.py      # creates ecommerce_ab_test.csv (seed 42, same file every time)
python ab_test_analysis.py      # prints results, saves ab_test_dashboard.png and results_summary.txt
```

## Files
| File | What it does |
|---|---|
| `generate_dataset.py` | Builds the simulated 8,000-visitor dataset |
| `ecommerce_ab_test.csv` | The generated data (8 columns: group, device, traffic source, session time, converted, revenue and more) |
| `ab_test_analysis.py` | All statistical tests, the dashboard and the recommendation |
| `results_summary.txt` | Full text output of the last run |
| `ab_test_dashboard.png` | 4-panel chart |

**Tools:** Python, pandas, NumPy, SciPy, matplotlib, seaborn
