"""python -m quant"""
import pandas as pd

from quant.bench import calibration, compare, train
from quant.models import digits, tabular

pd.set_option("display.width", 220)


def main() -> None:
    for name, data in (("digits (8x8 images, 10 classes)", digits()), ("tabular (200 features, 4 classes)", tabular())):
        m, Xtr, Xte, ytr, yte = train(data)
        print(f"\n== {name}: MLP 512x512, test rows {len(Xte):,}")
        print(compare(m, Xtr, Xte, yte).to_string(index=False))
        print("\nstatic int8 with different calibration data")
        print(calibration(m, Xtr, ytr, Xte, yte).to_string(index=False))


if __name__ == "__main__":
    main()
