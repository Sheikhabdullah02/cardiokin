"""Uses made-up patients, so nothing is downloaded."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import cardiokin


class Cardiokin(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, path in (("DATA", self.folder / "heart.csv"), ("OUT", self.folder / "results")):
            patcher = patch.object(cardiokin, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)

    def save(self, patients):
        """The first measurement decides the disease; the last is loud noise."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(patients, 13))
        num = np.where(x[:, 0] > 0, rng.integers(1, 5, patients), 0)
        x[:, 0] *= 3
        x[:, 12] *= 1000
        df = pd.DataFrame(x, columns=[f"m{i}" for i in range(13)]).assign(num=num)
        df.to_csv(cardiokin.DATA, index=False)
        return df

    def test_load_drops_incomplete_patients_and_hides_the_answer(self):
        df = self.save(20)
        df.loc[3, "m5"] = np.nan
        df.to_csv(cardiokin.DATA, index=False)
        x, y = cardiokin.load()
        self.assertEqual(len(x), 19)
        self.assertNotIn("num", x)
        self.assertEqual(y.tolist(), (df["num"].drop(3) > 0).astype(int).tolist())  # grades 1 to 4 all mean disease

    def test_full_run(self):
        self.save(297)
        cardiokin.main()
        result = json.loads((cardiokin.OUT / "results.json").read_text())
        (tn, fp), (fn, tp) = result["test_confusion_matrix"]
        self.assertEqual(tn + fp + fn + tp, 60)
        self.assertAlmostEqual(result["test_accuracy"], (tn + tp) / 60, places=3)
        self.assertAlmostEqual(result["test_sensitivity"], tp / (tp + fn), places=3)
        self.assertGreater(result["cv_accuracy"], result["cv_accuracy_without_scaling"] + 0.1)

    def test_unexpected_data_is_refused(self):
        self.save(50)
        with self.assertRaises(AssertionError):
            cardiokin.main()


if __name__ == "__main__":
    unittest.main()
