#!/usr/bin/env python3
"""Audit main versus full_reference SPEC-022 runs with the same seed.

The two modes are expected to share every evaluated quantity when the fixed
behavior library and reward table are complete. Label-count fields differ by
design because one mode observes old labels at the switch while the other
completes them from the table.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path


def _verify_manifest(run_dir: Path):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Run is not completed: {run_dir}")
    for name, meta in manifest["artifacts"].items():
        path = run_dir / name
        if not path.is_file():
            raise ValueError(f"Missing artifact: {path}")
        if path.stat().st_size != meta["bytes"] or sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Artifact hash mismatch: {path}")
    return manifest


def _file_hashes(run_dir: Path, manifest):
    hashes = {}
    for name, meta in manifest["artifacts"].items():
        path = run_dir / name
        if name.endswith(".gz"):
            import gzip
            payload = gzip.decompress(path.read_bytes())
        else:
            payload = path.read_bytes()
        hashes[name] = sha256(payload).hexdigest()
    return hashes


def audit(main_dir: Path, reference_dir: Path):
    main_manifest = _verify_manifest(main_dir)
    reference_manifest = _verify_manifest(reference_dir)
    main_options = dict(main_manifest["options"])
    reference_options = dict(reference_manifest["options"])
    main_options.pop("output", None)
    reference_options.pop("output", None)
    if main_options.get("observation_mode") != "main":
        raise ValueError("First run must use observation_mode=main")
    if reference_options.get("observation_mode") != "full_reference":
        raise ValueError("Second run must use observation_mode=full_reference")
    main_options.pop("observation_mode", None)
    reference_options.pop("observation_mode", None)
    options_equal = main_options == reference_options
    main_protocol = dict(main_manifest["protocol"])
    reference_protocol = dict(reference_manifest["protocol"])
    main_protocol.pop("observation_mode", None)
    reference_protocol.pop("observation_mode", None)
    protocol_equal = main_protocol == reference_protocol
    main_hashes = _file_hashes(main_dir, main_manifest)
    reference_hashes = _file_hashes(reference_dir, reference_manifest)
    common = sorted(set(main_hashes) & set(reference_hashes))
    identical_files = [name for name in common if main_hashes[name] == reference_hashes[name]]
    differing_files = [name for name in common if main_hashes[name] != reference_hashes[name]]
    main_summary = json.loads((main_dir / "summary.json").read_text())
    reference_summary = json.loads((reference_dir / "summary.json").read_text())
    checks = {
        "options_equal_except_mode": options_equal,
        "protocol_equal_except_mode": protocol_equal,
        "artifact_sets_equal": set(main_hashes) == set(reference_hashes),
        "identical_files": identical_files,
        "differing_files": differing_files,
        "completion_exact_equal": (
            all(row["completion_exact_equal"] for row in main_summary["completion_audits"].values())
            and all(row["completion_exact_equal"] for row in reference_summary["completion_audits"].values())
        ),
        "unseen_absent": (
            not any(row["unseen_present_in_table"] for row in main_summary["completion_audits"].values())
            and not any(row["unseen_present_in_table"] for row in reference_summary["completion_audits"].values())
        ),
        "branch_initial_checks_equal": main_summary["branch_initial_checks"] == reference_summary["branch_initial_checks"],
        "ages_equal": sorted(main_summary["branch_summaries"]) == sorted(reference_summary["branch_summaries"]),
    }
    metric_differences = []
    label_total_mismatches = []
    for age, main_document in sorted(main_summary["branch_summaries"].items()):
        reference_document = reference_summary["branch_summaries"].get(age)
        if reference_document is None:
            metric_differences.append({"age": age, "reason": "missing_reference"})
            continue
        for branch in ("retain", "reset_optimizer"):
            main_branch = main_document[branch]
            reference_branch = reference_document.get(branch)
            if reference_branch is None:
                metric_differences.append({"age": age, "branch": branch, "reason": "missing_reference"})
                continue
            for field in ("age_update", "cycle", "branch", "initial", "final",
                          "pure_new_regret_curve", "pure_new_q_mse_curve"):
                if main_branch.get(field) != reference_branch.get(field):
                    metric_differences.append({"age": age, "branch": branch, "field": field})
            for name, counts in main_branch["labels"].items():
                reference_counts = reference_branch["labels"].get(name, {})
                if (counts["visible_training_rows"] + counts["completed_training_rows"]
                        != reference_counts.get("visible_training_rows", 0)
                        + reference_counts.get("completed_training_rows", 0)):
                    label_total_mismatches.append({"age": age, "branch": branch, "objective": name})
    checks["branch_metric_differences"] = metric_differences
    checks["label_total_mismatches"] = label_total_mismatches
    checks["passed"] = (
        options_equal and protocol_equal and set(main_hashes) == set(reference_hashes)
        and checks["completion_exact_equal"] and checks["unseen_absent"]
        and checks["branch_initial_checks_equal"] and checks["ages_equal"]
        and not metric_differences and not label_total_mismatches
        and set(differing_files) <= {"summary.json"}
    )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_run", type=Path)
    parser.add_argument("reference_run", type=Path)
    args = parser.parse_args()
    result = audit(args.main_run, args.reference_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
