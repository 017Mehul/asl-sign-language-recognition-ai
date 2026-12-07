"""Check an unseen-signer report against explicit, predeclared release criteria."""
import argparse
import json
import math
from pathlib import Path


def validate(report, *, min_signers, min_support, min_f1, min_recall):
    if min_signers < 2 or min_support < 1 or not all(
        math.isfinite(value) and 0 < value <= 1 for value in (min_f1, min_recall)
    ):
        raise ValueError("Release thresholds must be positive and require at least two test signers.")
    protocol = report.get("evaluation_protocol", {})
    if protocol.get("type") != "signer_grouped_train_validation_test" or protocol.get("signer_disjoint") is not True:
        return ["Report did not use the signer-disjoint train/validation/test protocol."]
    split = protocol.get("split_sizes", {}).get("test", {})
    classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    if report.get("classes") != classes:
        return ["Release report must cover all A–Z labels."]
    results = report.get("classification_report", {})
    issues = []
    if not isinstance(split.get("signers"), int) or split["signers"] < min_signers:
        issues.append("Too few held-out test signers.")
    f1 = results.get("macro avg", {}).get("f1-score")
    if not isinstance(f1, (int, float)) or not math.isfinite(f1) or not min_f1 <= f1 <= 1:
        issues.append("Held-out macro F1 is missing or outside the release threshold.")
    for letter in classes:
        row = results.get(letter, {})
        recall = row.get("recall")
        support = row.get("support")
        if not isinstance(support, (int, float)) or not math.isfinite(support) or support < min_support:
            issues.append(f"{letter}: insufficient held-out samples.")
        if not isinstance(recall, (int, float)) or not math.isfinite(recall) or not min_recall <= recall <= 1:
            issues.append(f"{letter}: recall missing or outside the release threshold.")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--min-signers", type=int, required=True)
    parser.add_argument("--min-support", type=int, required=True)
    parser.add_argument("--min-f1", type=float, required=True)
    parser.add_argument("--min-recall", type=float, required=True)
    args = parser.parse_args()
    values = vars(args).copy()
    report_path = values.pop("report")
    try:
        issues = validate(json.loads(report_path.read_text(encoding="utf-8")), **values)
    except (TypeError, ValueError, AttributeError, OSError) as error:
        parser.error(str(error))
    if issues:
        parser.exit(1, "\n".join(issues) + "\n")
    print("Report met declared static-letter thresholds; device and consent checks are still required.")


if __name__ == "__main__":
    main()
