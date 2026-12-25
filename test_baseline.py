"""Verify the two historical test graphs against the exported Kaggle logits."""

import unittest

import torch

from explain import ROOT, read_graph, load_model, make_batch, explain


class BaselineTest(unittest.TestCase):
    def test_reference_and_attributions(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        model, config = load_model(ROOT / 'artifacts/ggnn.pt')
        for index, expected in enumerate((-1.2025888, -0.5571549)):
            with self.subTest(index=index):
                row = read_graph(ROOT / 'artifacts/examples.json', index)
                batch = make_batch(row, config)
                result = explain(model, batch, 32)
                self.assertAlmostEqual(result['logit'], expected, delta=1e-4)
                self.assertEqual(result['embedding_dim'], 200)
                self.assertEqual(len(result['node_scores']), len(row['node_metadata']))
                self.assertLess(abs(result['completeness_error']), .002)
                batch.targets = 1 - batch.targets
                self.assertAlmostEqual(model(batch)[0].item(), expected, delta=1e-4)


if __name__ == '__main__':
    unittest.main()
