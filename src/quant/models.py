"""Neural nets in scikit-learn, exported to ONNX at float32, then quantized to int8 with onnxruntime."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from skl2onnx import to_onnx
from sklearn.datasets import load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def digits():
    X, y = load_digits(return_X_y=True)
    return train_test_split(X.astype(np.float32), y, test_size=0.3, random_state=0, stratify=y)


def tabular(n: int = 30_000, d: int = 200):
    X, y = make_classification(n, d, n_informative=40, n_redundant=40, n_classes=4, n_clusters_per_class=3,
                               class_sep=1.2, random_state=0)
    return train_test_split(X.astype(np.float32), y, test_size=0.25, random_state=0)


def mlp(hidden=(512, 512), seed: int = 0):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden, max_iter=200, early_stopping=True, random_state=seed))


def export(model, X: np.ndarray, path: Path) -> Path:
    onx = to_onnx(model, X[:1], options={id(model.steps[-1][1]): {"zipmap": False}}, target_opset=17)
    path.write_bytes(onx.SerializeToString())
    return path


class Reader(CalibrationDataReader):
    def __init__(self, X: np.ndarray, name: str, batch: int = 64):
        self.chunks = iter([{name: X[i:i + batch]} for i in range(0, len(X), batch)])

    def get_next(self):
        return next(self.chunks, None)


def input_name(path: Path) -> str:
    return onnx.load(str(path)).graph.input[0].name


def quantize(fp32: Path, out_dir: Path, calib: np.ndarray) -> dict[str, Path]:
    """Dynamic: weights to int8, activations quantized on the fly. Static: activations too, with ranges
    measured on `calib` ahead of time."""
    pre = out_dir / "pre.onnx"
    # skl2onnx graphs use ai.onnx.ml ops that the symbolic shape pass can't follow, so skip just that pass
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    dyn = out_dir / "dynamic_int8.onnx"
    quantize_dynamic(str(pre), str(dyn), weight_type=QuantType.QInt8)
    sta = out_dir / "static_int8.onnx"
    quantize_static(str(pre), str(sta), Reader(calib, input_name(pre)), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    return {"float32": fp32, "dynamic int8": dyn, "static int8": sta}


def session(path: Path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def proba(sess: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    return np.asarray(sess.run(None, {sess.get_inputs()[0].name: X})[1])
