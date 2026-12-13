"""
NOTE: this data is SIMULATED. The Treatment lift (11.2% -> 13.8% conversion)
is written into the code below, so the analysis tries to recover a known effect.

Generates a synthetic A/B Testing dataset simulating an
E-commerce Checkout Page Redesign experiment.

Business scenario:
An e-commerce company redesigned its checkout page (fewer steps,
new "Buy Now" button color/placement) and wants to know if the
new design (Treatment) improves conversion rate and revenue per
user compared to the old design (Control).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N = 8000  # total visitors in the experiment

# 50/50 random assignment to Control / Treatment
group = np.random.choice(["Control", "Treatment"], size=N, p=[0.5, 0.5])

# Base conversion rates (Treatment has a real, modest lift)
base_conv_rate = {"Control": 0.112, "Treatment": 0.138}

converted = np.array([
    np.random.binomial(1, base_conv_rate[g]) for g in group
])

# Device type
device = np.random.choice(["Mobile", "Desktop", "Tablet"], size=N, p=[0.55, 0.35, 0.10])

# Session duration (seconds) - treatment slightly faster checkout
session_duration = np.where(
    group == "Treatment",
    np.random.normal(210, 55, N),
    np.random.normal(240, 60, N)
).clip(30, None)

# Revenue per user - only converted users have revenue > 0
# Treatment converters spend slightly more on average
base_revenue = np.where(
    group == "Treatment",
    np.random.normal(58, 18, N),
    np.random.normal(52, 17, N)
)
revenue = np.where(converted == 1, base_revenue.clip(10, None), 0)

# Random signup/visit dates across a 30-day experiment window
start_date = datetime(2026, 5, 1)
visit_date = [start_date + timedelta(days=int(np.random.randint(0, 30))) for _ in range(N)]

# Traffic source
traffic_source = np.random.choice(
    ["Organic Search", "Paid Ads", "Social Media", "Direct", "Email"],
    size=N, p=[0.35, 0.25, 0.15, 0.15, 0.10]
)

df = pd.DataFrame({
    "user_id": [f"U{100000+i}" for i in range(N)],
    "group": group,
    "visit_date": visit_date,
    "device_type": device,
    "traffic_source": traffic_source,
    "session_duration_sec": session_duration.round(1),
    "converted": converted,
    "revenue": revenue.round(2)
})

df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle rows

df.to_csv("ecommerce_ab_test.csv", index=False)
print("Dataset created: ecommerce_ab_test.csv")
print(df.shape)
print(df.groupby("group")["converted"].mean())
