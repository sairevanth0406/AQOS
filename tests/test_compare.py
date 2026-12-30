import unittest

from benchmarks import compare, predictors


class Statistics(unittest.TestCase):
    def test_cluster_weight_and_determinism(self):
        values = [("a", 1,0)]*20+[("b",0,1)]
        result = compare.paired(values,500,42)
        self.assertEqual(result,compare.paired(values[::-1],500,42))
        self.assertEqual(result["groups"],2)
        self.assertEqual(result["delta"],0)
        self.assertEqual(result["ci95"],[-1,1])
        self.assertIsNone(compare.paired(values[:20],500,42)["ci95"])
        self.assertIsNone(compare.paired([],500,42)["delta"])

    def test_negative_result(self):
        result = compare.paired([("a",0,1),("b",0,1)],100,42)
        self.assertEqual(result["ci95"],[-1,-1])
        self.assertEqual(result["negative"],2)

    def test_misses_do_not_fabricate_latency(self):
        g = dict(trials={"q":dict(error="timeout"),"v":dict(error="pressure",skipped=True)})
        results = [compare.outcome(g,key) for key in ("q","v",None)]
        stats = compare.summarize(results)
        self.assertEqual(stats["counts"],dict(failed=1,skipped=1,infeasible=1))
        self.assertIsNone(stats["elapsed_s"]["p95"])
        self.assertEqual(stats["score"],-1)
        self.assertEqual(stats["quality"],0)

    def test_mask_preserves_width(self):
        self.assertEqual(predictors.mask([2,4,6],{1}),[2,0,6])
