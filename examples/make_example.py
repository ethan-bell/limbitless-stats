"""
Generate a small synthetic study dataset with a known structure so every
README example and test runs against real, reproducible data with no IRB
concerns. Mirrors the lab's typical shape: Cohort (between), Trial 1-3
(within), R/L scores, demographics, and a 10-item SUS block.
"""

import numpy as np
import pandas as pd


def make_example(path="examples/example_study.xlsx", seed=42):
    rng = np.random.default_rng(seed)
    n = 40
    pid = [f"SUBJ-{i:03d}" for i in range(1, n + 1)]
    cohort = rng.choice([1, 2], size=n)
    gender = rng.choice(["F", "M"], size=n)
    age = rng.integers(18, 30, size=n)
    grip = np.round(rng.normal(35, 8, size=n), 1)

    # Cohort 2 improves more across trials (a real interaction to find).
    base = rng.normal(8, 2.5, size=n)
    rows = []
    for i in range(n):
        gain = 1.5 if cohort[i] == 2 else 0.6
        for t in (1, 2, 3):
            for side in ("right", "left"):
                val = (base[i] + gain * (t - 1)
                       + (0.5 if side == "right" else 0.0)
                       + rng.normal(0, 1.2))
                rows.append((pid[i], val, t, side))
    long = pd.DataFrame(
        rows, columns=["participant_id", "score", "trial", "side"])

    wide = long.pivot_table(
        index="participant_id",
        columns=["side", "trial"], values="score").reset_index()
    wide.columns = [
        c[0] if isinstance(c, tuple) and c[1] == "" else
        f"{c[0]}score_trial{c[1]}" if isinstance(c, tuple) else c
        for c in wide.columns
    ]

    meta = pd.DataFrame({
        "participant_id": pid, "cohort": cohort, "gender": gender,
        "age": age, "grip_strength": grip,
    })
    sus = {f"sus_{j}": rng.integers(1, 6, size=n) for j in range(1, 11)}
    meta = pd.concat([meta, pd.DataFrame(sus)], axis=1)

    # A PII column and a free-text column to prove quarantine works.
    meta["RecipientEmail"] = [f"user{i}@example.org" for i in range(n)]
    meta["other_comments"] = rng.choice(
        ["", "n/a", "felt the device was responsive and easy overall"],
        size=n)

    full = meta.merge(wide, on="participant_id", how="left")

    import os
    os.makedirs("examples", exist_ok=True)
    full.to_excel(path, index=False)
    return path


if __name__ == "__main__":
    print("Wrote", make_example())
