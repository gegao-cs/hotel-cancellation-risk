from pathlib import Path
import tempfile
import unittest

import pandas as pd

from booking_risk import CUTOFF, TARGET, booking_features, evaluate, make_bookings, split_bookings


class BookingRiskTests(unittest.TestCase):
    def test_generator_reproducible_and_has_both_targets(self):
        a = make_bookings(n=400)
        pd.testing.assert_frame_equal(a, make_bookings(n=400))
        self.assertEqual(set(a[TARGET]), {0, 1})
        self.assertTrue((a.label_known_at >= a.booked_at).all())
        self.assertTrue((a.label_known_at <= a.arrival_at).all())

    def test_time_split_holds_back_unresolved_bookings(self):
        rows = make_bookings(n=2500)
        train, test = split_bookings(rows)
        self.assertTrue((train.booked_at < CUTOFF).all())
        self.assertTrue((train.label_known_at < CUTOFF).all())
        self.assertTrue((test.booked_at >= CUTOFF).all())
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertLess(len(train) + len(test), len(rows))

    def test_model_input_does_not_include_leaky_fields(self):
        features = booking_features(make_bookings(n=10))
        self.assertEqual(len(features.columns), 8)
        self.assertFalse({TARGET, "final_status", "label_known_at", "arrival_at", "booked_at"} & set(features.columns))

    def test_end_to_end_writes_metrics_and_figure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            metrics = evaluate(make_bookings(n=1400), path)
            self.assertEqual(len(metrics), 4)
            self.assertTrue(metrics.average_precision.between(0, 1).all())
            self.assertAlmostEqual(metrics.loc[0, "roc_auc"], .5)
            self.assertTrue((path / "precision-recall.png").stat().st_size > 1000)
            self.assertEqual(pd.read_csv(path / "metrics.csv").shape[0], 4)


if __name__ == "__main__":
    unittest.main()
