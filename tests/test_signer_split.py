import unittest
import numpy as np
from training.signer_split import signer_disjoint_split

class SignerSplitTests(unittest.TestCase):
    def test_disjoint_and_repeatable_with_all_classes(self):
        signers = np.repeat([f"s{i}" for i in range(10)], 2)
        labels = np.tile(["A", "B"], 10)
        partitions = signer_disjoint_split(labels, signers)
        rerun = signer_disjoint_split(labels, signers)
        groups = [set(signers[part]) for part in partitions]
        for part, duplicate in zip(partitions, rerun):
            self.assertEqual(set(labels[part]), {"A", "B"})
            self.assertListEqual(part.tolist(), duplicate.tolist())
        self.assertEqual(sum(map(len, partitions)), len(labels))
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_does_not_fallback_when_class_is_unique_to_one_signer(self):
        with self.assertRaisesRegex(ValueError, "No signer-disjoint split"):
            signer_disjoint_split(["A", "A", "A", "B"], ["s0", "s1", "s2", "s3"])
