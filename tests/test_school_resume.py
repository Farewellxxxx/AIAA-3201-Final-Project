import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.school_nyu import MODELS, shard_fingerprints


class SchoolResumeTests(unittest.TestCase):
    def test_resume_fingerprints_inputs_and_every_model_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            labels = root / "labels"
            raw.mkdir()
            labels.mkdir()
            values = np.ones((480, 640), dtype=np.float32)
            np.save(raw / "0000.npy", values)
            np.savez(labels / "0000.npz", sam_labels=np.zeros((1, 1), dtype=np.int16))
            (root / "summary.json").write_text(json.dumps({"count": 1}))
            for method in MODELS:
                folder = root / "predictions" / method
                folder.mkdir(parents=True)
                np.save(folder / "0000.npy", values)
                (root / f"{method}.csv").write_text("id,rmse\n0,1\n")
            before = shard_fingerprints(root, [0], raw, labels)
            changed = root / "predictions" / "rollout_13" / "0000.npy"
            values[100, 100] = 2
            np.save(changed, values)
            after = shard_fingerprints(root, [0], raw, labels)
            self.assertEqual([key for key in before if before[key] != after[key]], ["rollout_13/0000"])
            changed.unlink()
            with self.assertRaises(FileNotFoundError):
                shard_fingerprints(root, [0], raw, labels)
