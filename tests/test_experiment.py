import unittest
import numpy as np
import pandas as pd
from synthetic_data import generate_events, temporal_split, FEATURES, TARGET
from train import select_threshold, threshold_metrics, run_experiment

class SyntheticRiskTests(unittest.TestCase):
    def test_determinism_and_unique_ids(self):
        a, b = generate_events(1800, 4), generate_events(1800, 4)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(a.event_id.is_unique)
        self.assertTrue(a.event_time_utc.is_monotonic_increasing)

    def test_split_order_no_overlap(self):
        d = generate_events(4000)
        x=temporal_split(d)
        self.assertEqual(sum(map(len,x.values())),len(d))
        self.assertLess(x["train"].event_time_utc.max(),x["validation"].event_time_utc.min())
        self.assertLess(x["validation"].event_time_utc.max(),x["test"].event_time_utc.min())
        self.assertTrue(set(x["train"].event_id).isdisjoint(x["test"].event_id))

    def test_no_future_or_label_features(self):
        self.assertTrue({"event_id","event_time_utc",TARGET}.isdisjoint(FEATURES))
        self.assertEqual(len(FEATURES), len(set(FEATURES)))

    def test_threshold_cost_selection(self):
        y=np.array([0,0,1,1])
        score=np.array([.05,.2,.09,.8])
        threshold,table=select_threshold(y,score)
        m=threshold_metrics(y,score,threshold)
        self.assertEqual(m["illustrative_cost_per_1000"],table.illustrative_cost_per_1000.min())
        self.assertEqual(m["false_negative"],0)
        self.assertEqual(m["false_positive"],1)

    def test_endpoints(self):
        y=[0,0,1,1]
        m=threshold_metrics(y,[0,0,0,0],.5)
        self.assertEqual(m["false_negative"],2)
        self.assertEqual(m["true_negative"],2)
        self.assertEqual(m["illustrative_cost_per_1000"],2500)

    def test_experiment_integrity(self):
        summary, evidence=run_experiment(4000)
        val=summary["validation"]
        chosen=summary["selection"]["model"]
        self.assertEqual(chosen,max(["logistic_regression","random_forest"],key=lambda k:val[k]["average_precision"]))
        m=summary["selected_holdout_threshold"]
        self.assertEqual(m["threshold"],summary["selection"]["threshold"])
        self.assertEqual(sum(m[k] for k in ("true_negative","false_positive","false_negative","true_positive")),
                         len(evidence["splits"]["test"]))
        for key,metrics in summary["holdout"].items():
            self.assertTrue(0<=metrics["average_precision"]<=1)
            self.assertTrue(0<=metrics["roc_auc"]<=1)
        self.assertAlmostEqual(summary["holdout"]["prior_baseline"]["average_precision"],
                               summary["split"]["test"]["prevalence"])

if __name__ == "__main__":
    unittest.main()
