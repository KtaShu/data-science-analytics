import unittest
import numpy as np
import pandas as pd
from shm_demo import generate, make_features, forecast, flag_faults


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate()
        cls.split = int(len(cls.df) * .8)

    def test_determinism_and_minute_frequency(self):
        pd.testing.assert_frame_equal(self.df, generate())
        self.assertEqual(len(self.df), 20160)
        self.assertTrue((self.df.index.to_series().diff().dropna() == pd.Timedelta(minutes=1)).all())
        self.assertFalse(self.df.iloc[:self.split].tilt_fault.any())
        self.assertFalse(self.df.iloc[:self.split].accel_fault.any())

    def test_features_do_not_change_with_future_values(self):
        changed = self.df.copy()
        changed.loc[changed.index[self.split:], "tilt_mrad"] += 100
        pd.testing.assert_frame_equal(make_features(self.df).iloc[:self.split],
                                      make_features(changed).iloc[:self.split])

    def test_forecast_boundary_and_metrics(self):
        result, metrics, train_n, test_n = forecast(self.df, "tilt_mrad", self.split)
        self.assertEqual(result.index[0], self.df.index[self.split] + pd.Timedelta(minutes=15))
        self.assertEqual(train_n, self.split - 15 - 60)
        self.assertEqual(test_n, len(self.df) - self.split - 15)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue(metrics["ridge"]["MAE"] >= 0)

    def test_threshold_independent_of_test_changes(self):
        changed = self.df.copy()
        changed.loc[changed.index[self.split:], "tilt_mrad"] += 100
        _, a = flag_faults(self.df, self.split, "tilt_mrad", "tilt_fault")
        _, b = flag_faults(changed, self.split, "tilt_mrad", "tilt_fault")
        self.assertEqual(a["threshold"], b["threshold"])
        self.assertGreater(a["recall"], 0)


if __name__ == "__main__":
    unittest.main()
