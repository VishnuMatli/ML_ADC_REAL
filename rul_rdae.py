"""Run the paper-style LSTM R-DAE bearing RUL pipeline in rul3.py.

Default run: Bearing1_3, LSTM encoder/decoder, direct next-value forecasting,
the paper's three start points, and five forecast-head seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path


BEARINGS = {
    "1_3": "Bearing1_3",
    "2_3": "Bearing2_3",
    "3_2": "Bearing3_2",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bearing", choices=BEARINGS, default="1_3")
    parser.add_argument("--epochs", type=int, default=150,
                        help="R-DAE training epochs (paper reproduction default: 150)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Forecast-head repetitions per paper start point")
    parser.add_argument("--forecast", choices=("value", "delta"), default="value",
                        help="Predict next feature value; value matches paper description")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-show", action="store_true",
                        help="Save all plots without opening interactive figure windows")
    args = parser.parse_args()

    if args.epochs < 1 or args.seeds < 1:
        parser.error("--epochs and --seeds must both be positive")

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    import rul3

    rul3.BEARING = args.bearing
    rul3.DECODER = "lstm"
    rul3.FORECAST = args.forecast
    rul3.EPOCHS = args.epochs
    rul3.SEEDS = args.seeds
    rul3.OUT = args.output_dir or Path(
        f"results/rul_rdae/{args.bearing}_lstm_{args.forecast}"
    )
    rul3.main()


if __name__ == "__main__":
    main()