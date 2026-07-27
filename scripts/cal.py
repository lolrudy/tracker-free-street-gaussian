"""Average evaluation metrics across experiment subdirectories."""

import argparse
import glob
import json
from pathlib import Path


def average_metrics(root_dir: Path, prefix: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}

    pattern = f"*/eval/metrics/{prefix}_*.json"
    for metrics_path in glob.glob(str(root_dir / pattern)):
        with open(metrics_path, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)

        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value)
            counts[name] = counts.get(name, 0) + 1

    return {name: total / counts[name] for name, total in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Average JSON evaluation metrics from experiment directories."
    )
    parser.add_argument("root_dir", type=Path, help="Experiment root directory")
    parser.add_argument(
        "--prefix",
        default="50000_images_full",
        help="Metrics filename prefix (default: %(default)s)",
    )
    args = parser.parse_args()

    metrics = average_metrics(args.root_dir, args.prefix)
    if not metrics:
        raise SystemExit(
            f"No metrics matching */eval/metrics/{args.prefix}_*.json "
            f"under {args.root_dir}"
        )

    output_path = args.root_dir / "average_metrics.txt"
    with open(output_path, "w", encoding="utf-8") as output_file:
        for name, value in sorted(metrics.items()):
            output_file.write(f"{name}: {value}\n")

    print(f"Saved averaged metrics to {output_path}")


if __name__ == "__main__":
    main()
