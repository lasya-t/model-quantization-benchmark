import tempfile
from pathlib import Path

import numpy as np
import pytest

from quant.bench import compare
from quant.models import digits, export, mlp, proba, quantize, session


@pytest.fixture(scope="module")
def fitted():
    Xtr, Xte, ytr, yte = digits()
    return mlp((256, 256)).fit(Xtr, ytr), Xtr, Xte, ytr, yte


def test_float32_onnx_matches_sklearn(fitted):
    m, Xtr, Xte, _, _ = fitted
    p = export(m, Xtr, Path(tempfile.mkdtemp()) / "m.onnx")
    assert np.abs(proba(session(p), Xte) - m.predict_proba(Xte)).max() < 1e-4


def test_quantized_models_are_smaller_and_mostly_agree(fitted):
    m, Xtr, Xte, _, yte = fitted
    t = compare(m, Xtr, Xte, yte, calib_rows=200).set_index("variant")
    assert (t.loc[["dynamic int8", "static int8"], "size_kb"] < t.loc["float32", "size_kb"] / 2).all()
    assert (t.same_class_as_float32 > 0.97).all()


def test_badly_scaled_calibration_hurts_static_quantization(fitted):
    m, Xtr, Xte, _, yte = fitted
    d = Path(tempfile.mkdtemp())
    fp32 = export(m, Xtr, d / "m.onnx")
    good = proba(session(quantize(fp32, d, Xtr[:300])["static int8"]), Xte).argmax(1)
    (d / "bad").mkdir()
    bad = proba(session(quantize(fp32, d / "bad", Xtr[:300] / 10)["static int8"]), Xte).argmax(1)
    assert (bad == yte).mean() < (good == yte).mean() - 0.05
