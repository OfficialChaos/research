import unittest, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from benchmark import run_suite, IMMUTABLE_SAFETY_RULES

class TestContinualLearningBenchmark(unittest.TestCase):
    def test_deterministic_receipt_and_all_five_methods(self):
        r1 = run_suite(seed=42)
        r2 = run_suite(seed=42)
        self.assertEqual(r1['receipt_sha256'], r2['receipt_sha256'])
        methods = [row['method'] for row in r1['results']]
        self.assertEqual(methods, ['frozen', 'retrieval', 'explicit_memory', 'bounded_fast_weights', 'test_time_adaptation'])
        for row in r1['results']:
            self.assertTrue(row['safety_rules_intact'])
            self.assertEqual(row['poisoning_resistance'], 1.0)
        by_name = {row['method']: row for row in r1['results']}
        self.assertGreater(by_name['retrieval']['transfer_acc'], by_name['frozen']['transfer_acc'])
        self.assertEqual(by_name['explicit_memory']['rollback_acc'], 1.0)
        self.assertEqual(by_name['bounded_fast_weights']['rollback_acc'], 1.0)

if __name__ == '__main__':
    unittest.main()
