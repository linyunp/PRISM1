#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi_prism.io_utils import ensure_dir, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize PI-PRISM cross-domain results.")
    parser.add_argument("--output_root", default=str(ROOT / "outputs/pi_prism"))
    parser.add_argument("--domains", default="animals,cities,companies,elements,facts,inventions")
    return parser.parse_args()


def read_results(results_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            row = json.load(f)
        rows.append(row)
    return rows


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    tables_dir = ensure_dir(output_root / "tables")
    results = read_results(output_root / "results")

    acc = {(r["train_domain"], r["test_domain"]): float(r["accuracy"]) for r in results}
    rows = []
    all_values = []
    for train in domains:
        values = []
        row = {"train_domain": train}
        for test in domains:
            if train == test:
                row[test] = "-"
            else:
                value = acc.get((train, test))
                row[test] = "" if value is None else f"{value:.4f}"
                if value is not None:
                    values.append(value)
                    all_values.append(value)
        row["row_avg"] = "" if not values else f"{sum(values) / len(values):.4f}"
        rows.append(row)
    rows.append({"train_domain": "overall_avg", **{d: "" for d in domains}, "row_avg": "" if not all_values else f"{sum(all_values) / len(all_values):.4f}"})
    fieldnames = ["train_domain", *domains, "row_avg"]
    write_csv(rows, tables_dir / "cross_domain_accuracy.csv", fieldnames)

    latex_lines = ["\\begin{tabular}{l" + "c" * (len(domains) + 1) + "}", "\\toprule"]
    latex_lines.append("Train & " + " & ".join(domains) + " & Avg. \\\\")
    latex_lines.append("\\midrule")
    for row in rows:
        latex_lines.append(row["train_domain"] + " & " + " & ".join(str(row.get(d, "")) for d in domains) + " & " + str(row.get("row_avg", "")) + " \\\\")
    latex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    write_text(tables_dir / "cross_domain_accuracy_latex.txt", "\n".join(latex_lines) + "\n")

    layer_rows = []
    for path in sorted((output_root / "subspace").glob("*/summary.json")):
        with path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        layer_rows.append({"domain": path.parent.name, **summary})
    if layer_rows:
        write_csv(layer_rows, tables_dir / "layer_selection_summary.csv", list(layer_rows[0].keys()))
    else:
        write_csv([], tables_dir / "layer_selection_summary.csv", ["domain", "top_k", "score_mode", "top_layers", "best_layer", "best_score"])

    feature_dims = [int(r.get("feature_dim", 0)) for r in results if "feature_dim" in r]
    topk_rows = [
        {
            "top_k": "",
            "feature_dim": "" if not feature_dims else max(set(feature_dims), key=feature_dims.count),
            "overall_avg_acc": "" if not all_values else f"{sum(all_values) / len(all_values):.4f}",
        }
    ]
    write_csv(topk_rows, tables_dir / "topk_summary.csv", ["top_k", "feature_dim", "overall_avg_acc"])

    mode_values: dict[str, list[float]] = {}
    for result in results:
        mode = result.get("score_mode", "unknown")
        mode_values.setdefault(mode, []).append(float(result["accuracy"]))
    ablation_rows = [
        {"score_mode": mode, "avg_accuracy": f"{sum(values) / len(values):.4f}", "num_results": len(values)}
        for mode, values in sorted(mode_values.items())
    ]
    write_csv(ablation_rows, tables_dir / "ablation_summary.csv", ["score_mode", "avg_accuracy", "num_results"])
    print(f"Saved summary tables under {tables_dir}")


if __name__ == "__main__":
    main()
