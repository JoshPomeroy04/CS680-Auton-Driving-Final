import unittest
from rare_hazards.metrics import iou, matched_gt_indices, latency_summary


class TestMetrics(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0,0,10,10], [5,5,15,15]), 25 / 175)
        self.assertEqual(iou([0,0,10,10], [20,20,30,30]), 0.0)
        self.assertEqual(iou([0,0,10,10], [0,0,10,10]), 1.0)

    def test_no_reused_prediction(self):
        gt = [[0,0,10,10], [0,0,10,10]]
        pred = [[0,0,10,10]]
        self.assertEqual(len(matched_gt_indices(gt,pred)), 1)

    def test_bipartite_reassignment(self):
        # GT0 matches both predictions, GT1 matches only prediction0.
        # Maximum cardinality = 2, not 1.
        gt = [[0,0,10,10], [0,0,10,10]]
        pred = [[0,0,10,10], [0,0,10,10]]
        self.assertEqual(len(matched_gt_indices(gt,pred)), 2)

    def test_latency(self):
        s = latency_summary([10, 20, 30])
        self.assertEqual(s["mean_ms"], 20)
        self.assertEqual(s["median_ms"], 20)
        self.assertEqual(s["p95_ms"], 29)

if __name__ == "__main__":
    unittest.main()
