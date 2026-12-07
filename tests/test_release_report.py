import json
import tempfile
import unittest
from pathlib import Path

from training.check_release_report import artifact_sha256, check_artifacts, validate


class ReleaseReportTests(unittest.TestCase):
    def test_sample_split_cannot_pass(self):
        self.assertIn("signer-disjoint", validate({}, min_signers=3, min_support=10,
                                                 min_f1=.8, min_recall=.7)[0])

    def test_requires_enough_signers_support_and_per_class_recall(self):
        report = {
            "classes": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            "evaluation_protocol": {"type": "signer_grouped_train_validation_test", "signer_disjoint": True,
                                    "split_sizes": {"test": {"signers": 4, "samples": 520}}},
            "classification_report": {c: {"support": 20, "recall": .9} for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
        }
        report["classification_report"]["macro avg"] = {"f1-score": .89}
        kwargs = dict(min_signers=4, min_support=12, min_f1=.85, min_recall=.8)
        self.assertEqual(validate(report, **kwargs), [])
        report["classification_report"]["J"] = {"support": 3, "recall": .5}
        self.assertEqual(len(validate(report, **kwargs)), 3)

    def test_evidence_is_bound_to_model_and_label_file(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "fixture.h5"
            labels = Path(folder) / "labels.json"
            model.write_bytes(b"not a real model")
            classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            labels.write_text(json.dumps(classes), encoding="utf-8")
            evidence = {"classes": classes, "artifacts_sha256": {
                "model": artifact_sha256(model), "labels": artifact_sha256(labels),
            }}
            self.assertEqual(check_artifacts(evidence, model, labels), [])
            model.write_bytes(b"a different fixture")
            self.assertIn("model artifact does not match", check_artifacts(evidence, model, labels)[0])
            evidence["artifacts_sha256"]["model"] = artifact_sha256(model)
            labels.write_text(json.dumps(classes[::-1]), encoding="utf-8")
            evidence["artifacts_sha256"]["labels"] = artifact_sha256(labels)
            self.assertIn("order does not match", check_artifacts(evidence, model, labels)[0])
