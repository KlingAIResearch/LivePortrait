import datetime
import pathlib
import pickle
import tempfile
import unittest

import numpy as np

from src.utils.template_pickle import load_template


class TemplatePickleTest(unittest.TestCase):
    def test_checked_in_template(self):
        path = pathlib.Path(__file__).resolve().parents[1] / "assets/examples/driving/d1.pkl"
        template = load_template(path)
        self.assertEqual(template["n_frames"], 16)
        self.assertEqual(template["motion"][0]["scale"].dtype, np.float32)

    def test_generated_template(self):
        template = {
            "n_frames": 1,
            "output_fps": 25,
            "motion": [{
                key: np.zeros(shape, dtype=np.float32)
                for key, shape in {
                    "scale": (1, 1, 1), "R": (1, 3, 3), "exp": (1, 21, 3),
                    "t": (1, 1, 3), "kp": (1, 21, 3), "x_s": (1, 21, 3),
                }.items()
            }],
            "c_eyes_lst": [np.zeros((1, 2), dtype=np.float32)],
            "c_lip_lst": [np.zeros((1, 2), dtype=np.float32)],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = pathlib.Path(temp_dir) / "template.pkl"
            for protocol in (4, 5):
                path.write_bytes(pickle.dumps(template, protocol=protocol))
                loaded = load_template(path)
                self.assertEqual(loaded["n_frames"], 1)
                np.testing.assert_array_equal(loaded["motion"][0]["R"], template["motion"][0]["R"])

    def test_rejects_non_template_global(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = pathlib.Path(temp_dir) / "template.pkl"
            path.write_bytes(pickle.dumps(datetime.datetime(2024, 1, 1)))
            with self.assertRaises(pickle.UnpicklingError):
                load_template(path)


if __name__ == "__main__":
    unittest.main()
