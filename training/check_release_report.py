"""Check an unseen-signer report against explicit, predeclared release criteria."""
import argparse
import hashlib
import re
import json
import math
from pathlib import Path


def artifact_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_artifacts(report, model, labels):
    expected = report.get("artifacts_sha256")
    if not isinstance(expected, dict):
        return ["Report is not bound to model and label artifacts."]
    issues = []
    for field, path in (("model", model), ("labels", labels)):
        value = expected.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            issues.append(f"Report is missing the {field} SHA-256.")
        elif artifact_sha256(path) != value:
            issues.append(f"The {field} artifact does not match the report.")
    if not issues and json.loads(labels.read_text(encoding="utf-8")) != report.get("classes"):
        issues.append("Label artifact order does not match the evaluated classes.")
    return issues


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
    if type(split.get("signers")) is not int or split["signers"] < min_signers:
        issues.append("Too few held-out test signers.")
    f1 = results.get("macro avg", {}).get("f1-score")
    if type(f1) not in (int, float) or not math.isfinite(f1) or not min_f1 <= f1 <= 1:
        issues.append("Held-out macro F1 is missing or outside the release threshold.")
    total = 0
    for letter in classes:
        row = results.get(letter, {})
        recall = row.get("recall")
        support = row.get("support")
        if type(support) not in (int, float) or not math.isfinite(support) or support % 1 or support < 0:
            issues.append(f"{letter}: invalid held-out sample count.")
        else:
            total += int(support)
            if support < min_support:
                issues.append(f"{letter}: insufficient held-out samples.")
        if type(recall) not in (int, float) or not math.isfinite(recall) or not min_recall <= recall <= 1:
            issues.append(f"{letter}: recall missing or outside the release threshold.")
    samples = split.get("samples")
    if type(samples) is not int or samples != total or total < min_signers:
        issues.append("Per-letter sample counts do not match the held-out split.")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--min-signers", type=int, required=True)
    parser.add_argument("--min-support", type=int, required=True)
    parser.add_argument("--min-f1", type=float, required=True)
    parser.add_argument("--min-recall", type=float, required=True)
    args = parser.parse_args()
    values = vars(args).copy()
    report_path = values.pop("report")
    model_path = values.pop("model")
    labels_path = values.pop("labels")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        issues = validate(report, **values) + check_artifacts(report, model_path, labels_path)
    except (TypeError, ValueError, AttributeError, OSError) as error:
        parser.error(str(error))
    if issues:
        parser.exit(1, "\n".join(issues) + "\n")
    print("Report met declared static-letter thresholds; device and consent checks are still required.")


if __name__ == "__main__":
    main()
