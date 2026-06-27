"""Generate the three demo datasets with controlled conversion counts so each
lands a specific, reproducible verdict:

  winner.csv      clear ship   (control 10.0%, treatment 13.0%, large n)
  null.csv        no effect    (both ~10.0%, large n)
  borderline.csv  keep running (control 10.0%, treatment 11.2%, p ~ 0.05)

Each row is one user: variant, user_id, conversion (0/1), revenue.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(42)


def make(name: str, n_c: int, x_c: int, n_t: int, x_t: int) -> None:
    rows = []
    for variant, n, x in [("control", n_c, x_c), ("treatment", n_t, x_t)]:
        conv = np.zeros(n, dtype=int)
        conv[:x] = 1
        RNG.shuffle(conv)
        # Revenue only for converters; treatment converters spend a touch more.
        scale = 42.0 if variant == "treatment" else 40.0
        rev = np.where(conv == 1, RNG.lognormal(mean=np.log(scale), sigma=0.6, size=n), 0.0)
        rows.append(pd.DataFrame({"variant": variant, "conversion": conv,
                                  "revenue": np.round(rev, 2)}))
    df = pd.concat(rows, ignore_index=True)
    df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)  # shuffle arrival order
    df.insert(1, "user_id", [f"u{i:06d}" for i in range(len(df))])
    df.to_csv(OUT / name, index=False)
    pc, pt = x_c / n_c, x_t / n_t
    print(f"{name}: control {pc:.3%} ({x_c}/{n_c}), treatment {pt:.3%} "
          f"({x_t}/{n_t}), rel lift {(pt-pc)/pc:+.1%}")


if __name__ == "__main__":
    make("winner.csv",     n_c=8000,  x_c=800,  n_t=8000,  x_t=1040)  # +30%, decisive
    make("null.csv",       n_c=60000, x_c=6000, n_t=60000, x_t=6030)  # +0.5%, well-powered null
    make("borderline.csv", n_c=5000,  x_c=500,  n_t=5000,  x_t=560)   # +12%, p ~ 0.05
