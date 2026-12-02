"""Enrich saved OED fit JSONs with local parameter uncertainty."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.jacobian_analysis.parameter_uncertainty import estimate_uncertainty

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"
DEFAULT_INPUT = OUTPUT_ROOT / "oed_revised2"
DEFAULT_OUTPUT = OUTPUT_ROOT / "oed_revised2_jacob"


def run_pipeline(input_dir, output_dir, confidence=0.95, rcond=1e-8, max_rmse_gap=0.01):
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(input_dir):
        raise ValueError("Output must be outside the input directory")
    if not 0 < confidence < 1 or not 0 < rcond < 1:
        raise ValueError("Confidence and rank tolerance must be between zero and one")
    if not np.isfinite(max_rmse_gap) or max_rmse_gap < 0:
        raise ValueError("Maximum RMSE gap must be finite and non-negative")
    paths = sorted(input_dir.rglob("*.json"))
    if not paths:
        raise ValueError(f"No JSON files in {input_dir}")

    statuses = Counter()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        try:
            result = estimate_uncertainty(data, confidence, rcond)
            gap = abs(result["recomputed_rmse"] - data["meta"]["train_rmse"])
            result["train_rmse_gap"] = gap
            result["max_rmse_gap"] = max_rmse_gap
            if gap > max_rmse_gap:
                result["status"] = "rmse_mismatch"
        except (KeyError, TypeError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            result = {"status": "error", "confidence_level": confidence, "message": str(error)}
        data["jacobian_analysis"] = result

        destination = output_dir / path.relative_to(input_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            try:
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.close()
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)
        statuses[result["status"]] += 1

    return dict(statuses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--rcond", type=float, default=1e-8, help="Relative SVD rank tolerance")
    parser.add_argument(
        "--max-rmse-gap", type=float, default=0.01,
        help="Maximum absolute gap between saved and recomputed train RMSE",
    )
    args = parser.parse_args()
    try:
        statuses = run_pipeline(
            args.input_dir, args.output_dir, args.confidence, args.rcond, args.max_rmse_gap,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"{sum(statuses.values())} JSON files written to {args.output_dir}: {statuses}")


if __name__ == "__main__":
    main()
