import unittest

from training.check_release_report import validate


class ReleaseReportTests(unittest.TestCase):
    def test_sample_split_cannot_pass(self):
        self.assertIn("signer-disjoint", validate({}, min_signers=3, min_support=10,
                                                 min_f1=.8, min_recall=.7)[0])

    def test_requires_enough_signers_support_and_per_class_recall(self):
        report = {
            "classes": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            "evaluation_protocol": {"type": "signer_grouped_train_validation_test", "signer_disjoint": True,
                                    "split_sizes": {"test": {"signers": 4}}},
            "classification_report": {c: {"support": 20, "recall": .9} for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
        }
        report["classification_report"]["macro avg"] = {"f1-score": .89}
        kwargs = dict(min_signers=4, min_support=12, min_f1=.85, min_recall=.8)
        self.assertEqual(validate(report, **kwargs), [])
        report["classification_report"]["J"] = {"support": 3, "recall": .5}
        self.assertEqual(len(validate(report, **kwargs)), 2)
