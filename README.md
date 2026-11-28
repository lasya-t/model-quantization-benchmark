# model-quantization-benchmark

How much do you lose, and how much do you gain, by quantizing a neural network from float32 to int8? Two
scikit-learn MLPs (512×512 hidden layers) are exported to ONNX, then quantized with onnxruntime in two ways:

- **dynamic:** weights stored as int8, activations quantized on the fly for each call
- **static:** weights and activations int8, with activation ranges measured ahead of time on calibration rows

The tracker listed PyTorch for this; the same questions are answered here with ONNX Runtime, which is
what a scikit-learn or PyTorch model would usually be served with anyway.

## Results

`python -m quant` (with `PYTHONPATH=src`), one thread, a 2-core cloud VM. Accuracy and size are exact;
**timings move by 20–50% between runs**, so read the speedups as rough.

**Digits** (8×8 images, 10 classes, 540 test rows)

| variant | size | accuracy | same class as float32 | max probability change | batch of 1,000 | single row |
|---|---|---|---|---|---|---|
| float32 | 1,177 KB | 0.9556 | – | – | 3.98 ms | 39 µs |
| dynamic int8 | 301 KB | 0.9593 | 99.3% | 0.22 | 1.92 ms (2.1×) | 51 µs |
| static int8 | 301 KB | 0.9574 | 99.8% | 0.12 | 2.22 ms (1.8×) | 63 µs |

**Tabular** (200 features, 4 classes, 7,500 test rows)

| variant | size | accuracy | same class as float32 | max probability change | batch of 1,000 | single row |
|---|---|---|---|---|---|---|
| float32 | 1,439 KB | 0.9077 | – | – | 9.94 ms | 62 µs |
| dynamic int8 | 367 KB | 0.9069 | 99.7% | 0.09 | 4.08 ms (2.4×) | 39 µs |
| static int8 | 367 KB | 0.9065 | 99.5% | 0.09 | 4.13 ms (2.4×) | 52 µs |

- **Size drops by 74%** either way: four bytes per weight become one.
- **Accuracy barely moves:** within 0.4 points, sometimes up on the small digits test set, which is noise.
  But 0.3–0.7% of rows change class, and single probabilities can shift by up to 0.22. If a downstream rule
  uses a threshold on the probability, check the rows near it.
- **Batches get 2–2.5× faster.** Single rows don't reliably get faster. On the small digits model,
  quantizing and dequantizing each call costs more than the int8 arithmetic saves. Quantization pays off for
  big matrices, not for tiny ones.
- **Static wasn't faster than dynamic here.** The QDQ format adds quantize/dequantize nodes around each
  layer, and for networks this size that overhead matters as much as the saving.

**What the calibration data does to static quantization**

| calibration data | digits accuracy | tabular accuracy |
|---|---|---|
| 500 random training rows | 0.9630 | 0.9072 |
| 20 random training rows | 0.9593 | 0.9064 |
| 500 rows of one class only | 0.9593 | 0.9075 |
| 500 rows at 1/10 scale (a unit mix-up) | **0.6759** | **0.8183** |

I expected one-class calibration to hurt, and it didn't. The scaler sits inside the ONNX graph, so every
class produces activations in a similar range. Even 20 rows were enough. What breaks it is calibrating on
data that's scaled differently from real traffic, for example a sample taken before a unit change. Then the
activation ranges are wrong, values clip, and accuracy falls by up to 28 points with no error raised.

## Notes

- skl2onnx graphs contain `ai.onnx.ml` operators that onnxruntime's symbolic shape inference can't follow, so
  `quant_pre_process` runs with `skip_symbolic_shape=True`.
- Probabilities come out as a plain tensor (`zipmap=False`).

## Layout

```
src/quant/models.py   data, MLPs, ONNX export, quantization, sessions
src/quant/bench.py    size/speed/accuracy table, calibration experiment
tests/                pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m quant
pytest -q
```
