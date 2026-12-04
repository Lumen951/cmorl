"""Rebuild comparison tables and static figures from local runs or legacy JSON."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import tomllib


METHODS = {"none": ("CORE3", 0, "-", "o"), "redo": ("+ ReDo", 1, "--", "s"),
           "cbp": ("+ CBP", 2, ":", "^")}
PALETTES = {"light": ("#257de0", "#f47230", "#00b894"),
            "dark": ("#338ced", "#e76624", "#00a888")}


def read_run(path, split="evaluation"):
    path = Path(path)
    if path.is_dir():
        with (path / "manifest.json").open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest["status"] != "completed":
            raise ValueError(f"Run is {manifest['status']}, not completed: {path}")
        with (path / "config.resolved.toml").open("rb") as handle:
            config = tomllib.load(handle)
        with (path / split / "scalars.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            for key in ("seed", "stage_index", "environment_step", "stage_step", "update"):
                row[key] = int(row[key])
            row["value"] = float(row["value"])
        return config, rows
    if split != "evaluation":
        raise ValueError("Legacy JSON does not contain the per-update training trajectory")
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("purpose") not in ("diagnostic_tree_core3_style", "ftn7_core3_port_pilot"):
        raise ValueError("Only CORE3-style result JSON can be imported")
    if data.get("schema_version") == 3 and data.get("config_file"):
        return read_run(path.parent, split)
    config = data["config"]
    method = data["recycling"]["method"]
    rows = []
    for stage_index, stage in enumerate(data["results"]):
        for point in stage["curve"]:
            for group, metrics in point["evaluation"].items():
                for metric in ("mean_regret", "mean_utility"):
                    if metrics[metric] is not None:
                        rows.append({"run_id": path.stem, "method": method, "seed": config["seed"],
                                     "environment": config.get("environment") if isinstance(config.get("environment"), str)
                                     else "diagnostic_tree", "stage_index": stage_index, "stage": stage["stage"],
                                     "stage_step": point["stage_step"], "environment_step": point["environment_step"],
                                     "update": "", "metric": f"{group}/{metric}", "value": metrics[metric]})
    return config, rows


def comparison_signature(config):
    # Method settings, seed and recording do not define the common task/budget.
    excluded = {"seed", "recycling", "recording"}
    return json.dumps({key: value for key, value in config.items() if key not in excluded}, sort_keys=True)


def collect_runs(paths, split, metric):
    rows = []
    signature = None
    repeats = set()
    method_settings = {}
    for path in paths:
        config, items = read_run(path, split)
        current = comparison_signature(config)
        if signature is not None and signature != current:
            raise ValueError("Runs have different environment, schedule, budgets or non-method settings; compare separately")
        signature = current
        method = config["recycling"]["method"]
        if method not in METHODS:
            raise ValueError(f"Unsupported method: {method}")
        settings = json.dumps(config["recycling"], sort_keys=True)
        if method in method_settings and method_settings[method] != settings:
            raise ValueError("Different settings of one method must be analyzed separately")
        method_settings[method] = settings
        identity = (method, config["seed"])
        if identity in repeats:
            raise ValueError(f"Duplicate method/seed is not an independent replicate: {identity}")
        repeats.add(identity)
        rows.extend(item for item in items if item["metric"] == metric)
    if not rows:
        raise ValueError(f"Metric not found: {metric}")
    by_point = defaultdict(list)
    for row in rows:
        by_point[(row["method"], row["stage_index"], row["environment_step"])].append(row)
    points = []
    for (method, stage_index, step), items in sorted(by_point.items()):
        values = [float(item["value"]) for item in items]
        # Multiple updates can share an environment step at UTD > 1. Do not call
        # them independent seeds: select the last recorded update per seed.
        by_seed = {item["seed"]: float(item["value"]) for item in items}
        values = list(by_seed.values())
        points.append({"method": method, "stage_index": stage_index, "stage": items[0]["stage"],
                       "environment_step": step, "mean": statistics.mean(values),
                       "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                       "n_seeds": len(values)})
    return rows, points


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_figure(points, metric, split, directory, theme="light"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, grid = (("#ffffff", "#191919", "#e7e7e7") if theme == "light"
                          else ("#191919", "#efefef", "#303030"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.edgecolor": grid, "svg.fonttype": "none"}):
        figure, axis = plt.subplots(figsize=(10.5, 5.4), layout="constrained", facecolor=surface)
        axis.set_facecolor(surface)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color=grid, linewidth=0.6)
        axis.set_axisbelow(True)
        multiple = any(point["n_seeds"] > 1 for point in points)
        legend_methods = set()
        endpoints = []
        stage_names = {}
        for method, (label, slot, line_style, marker) in METHODS.items():
            method_points = [point for point in points if point["method"] == method]
            if not method_points:
                continue
            for stage_index in sorted({point["stage_index"] for point in method_points}):
                segment = sorted((point for point in method_points if point["stage_index"] == stage_index),
                                 key=lambda point: point["environment_step"])
                xs = [point["environment_step"] for point in segment]
                ys = [point["mean"] for point in segment]
                stage_names[stage_index] = (segment[0]["stage"], min(xs))
                axis.plot(xs, ys, label=label if method not in legend_methods else None,
                          color=PALETTES[theme][slot], linestyle=line_style, marker=marker,
                          markersize=8, markeredgecolor=surface, markeredgewidth=1.5, linewidth=2)
                legend_methods.add(method)
                if multiple:
                    axis.fill_between(xs, [p["mean"] - p["std"] for p in segment],
                                      [p["mean"] + p["std"] for p in segment],
                                      color=PALETTES[theme][slot], alpha=0.12, linewidth=0)
            end = max(method_points, key=lambda p: (p["stage_index"], p["environment_step"]))
            endpoints.append((end["mean"], end["environment_step"], label))
        for rank, (value, step, label) in enumerate(sorted(endpoints)):
            axis.annotate(label, (step, value),
                          xytext=(18, (rank - (len(endpoints) - 1) / 2) * 18),
                          textcoords="offset points", color=ink, fontsize=9,
                          va="center", annotation_clip=False,
                          arrowprops={"arrowstyle": "-", "color": grid, "linewidth": 0.8})
        for stage_index, (name, start) in sorted(stage_names.items()):
            if stage_index > 0:
                axis.axvline(start, color=grid, linewidth=0.8)
            axis.text(start, 1.02, name, transform=axis.get_xaxis_transform(), color=ink, fontsize=8)
        axis.set_xlabel("Environment interactions")
        axis.set_ylabel(metric.replace("/", " / ").replace("_", " "))
        axis.margins(x=0.15, y=0.12)
        if len(legend_methods) > 1:
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=len(legend_methods),
                        frameon=False, labelcolor=ink)
        qualification = "Mean ± 1 SD across independent seeds" if multiple else "Single seed · no uncertainty estimate"
        if metric.startswith("all_seen/"):
            qualification += " · encountered objective set changes at stage boundaries"
        figure.suptitle(f"CORE3-style pilot — {metric.replace('_', ' ')}", fontsize=14, fontweight="bold", color=ink)
        axis.set_title(qualification, fontsize=9, loc="left", color=ink, pad=30)
        for extension in ("png", "svg", "pdf"):
            figure.savefig(directory / f"comparison.{extension}", dpi=180, facecolor=surface)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "evaluation"), default="evaluation")
    parser.add_argument("--metric", default="all_seen/mean_regret")
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    args = parser.parse_args()
    try:
        rows, points = collect_runs(args.runs, args.split, args.metric)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_table(args.output_dir / "measurements.csv", rows)
        write_table(args.output_dir / "plot_points.csv", points)
        make_figure(points, args.metric, args.split, args.output_dir, args.theme)
        (args.output_dir / "provenance.json").write_text(json.dumps({
            "inputs": [str(path) for path in args.runs], "split": args.split, "metric": args.metric,
            "theme": args.theme, "smoothing": "none", "band": "sample_std_across_independent_seeds",
            "legacy_limit": "Only recorded evaluation samples can be imported from old JSON",
        }, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved comparison tables and PNG/SVG/PDF figures to {args.output_dir}")


if __name__ == "__main__":
    main()
