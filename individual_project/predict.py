"""Classify one 15-minute measurement with the saved KMeans model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from run_analysis import PROJECT_DIR, FEATURES, classify_measurement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usage", type=float, required=True, help="Потребление, кВт·ч за 15 минут")
    parser.add_argument("--reactive", type=float, required=True, help="Отстающая реактивная энергия, квар·ч за 15 минут")
    parser.add_argument("--model", type=Path, default=PROJECT_DIR / "results" / "mode_model.joblib")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("Модель не найдена. Сначала запустите run_analysis.py")
    bundle = joblib.load(args.model)
    try:
        mode = classify_measurement(bundle, {FEATURES[0]: args.usage, FEATURES[1]: args.reactive})
    except ValueError as exc:
        parser.error(str(exc))
    print(mode)


if __name__ == "__main__":
    main()
