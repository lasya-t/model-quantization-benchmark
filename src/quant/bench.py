"""Size, speed and accuracy of each variant, and what the calibration data does to static quantization."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models import export, mlp, proba, quantize, session


def _median_time(fn, reps: int) -> float:
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def compare(model, Xtr, Xte, yte, calib_rows: int = 500) -> pd.DataFrame:
    d = Path(tempfile.mkdtemp(prefix="quant_"))
    paths = quantize(export(model, Xtr, d / "model.onnx"), d, Xtr[:calib_rows])
    ref = None
    rows = []
    for name, p in paths.items():
        s = session(p)
        pr = proba(s, Xte)
        if ref is None:
            ref = pr
        one = Xte[:1]
        single = _median_time(lambda: proba(s, one), 500)
        batch = _median_time(lambda: proba(s, Xte[:1000]), 20)
        rows.append({"variant": name, "size_kb": p.stat().st_size // 1024,
                     "accuracy": round(float((pr.argmax(1) == yte).mean()), 4),
                     "same_class_as_float32": round(float((pr.argmax(1) == ref.argmax(1)).mean()), 4),
                     "max_prob_diff": round(float(np.abs(pr - ref).max()), 3),
                     "single_row_us": round(single * 1e6, 1), "batch_1000_ms": round(batch * 1e3, 2)})
    t = pd.DataFrame(rows)
    base = t.iloc[0]
    t["speedup_batch"] = (base.batch_1000_ms / t.batch_1000_ms).round(2)
    t["speedup_single"] = (base.single_row_us / t.single_row_us).round(2)
    return t


def calibration(model, Xtr, ytr, Xte, yte) -> pd.DataFrame:
    """Static quantization fixes each activation's range from the calibration rows. Rows that don't look
    like real traffic give ranges that clip or waste resolution."""
    d = Path(tempfile.mkdtemp(prefix="calib_"))
    fp32 = export(model, Xtr, d / "model.onnx")
    ref = proba(session(fp32), Xte).argmax(1)
    rng = np.random.default_rng(0)
    sets = {
        "500 random training rows": Xtr[rng.choice(len(Xtr), 500, replace=False)],
        "20 random training rows": Xtr[rng.choice(len(Xtr), 20, replace=False)],
        "500 rows of one class only": Xtr[ytr == ytr.min()][:500],
        "500 rows at 1/10 scale (a unit mix-up)": Xtr[:500] / 10,
    }
    rows = []
    for name, calib in sets.items():
        sub = d / name.replace(" ", "_").replace("/", "_")
        sub.mkdir()
        p = quantize(fp32, sub, calib)["static int8"]
        pr = proba(session(p), Xte).argmax(1)
        rows.append({"calibration_data": name, "accuracy": round(float((pr == yte).mean()), 4),
                     "same_class_as_float32": round(float((pr == ref).mean()), 4)})
    return pd.DataFrame(rows)


def train(data, hidden=(512, 512)):
    Xtr, Xte, ytr, yte = data
    return mlp(hidden).fit(Xtr, ytr), Xtr, Xte, ytr, yte
