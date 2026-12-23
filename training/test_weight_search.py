from importlib.util import find_spec
import unittest

from . import ridge, weight_search as search


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class WeightSearch(unittest.TestCase):
    def test_cached_terms_match_dense_fit_and_skip_non_adjacent_frames(self):
        import torch
        torch.manual_seed(93)
        base = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.SiLU(),
                                   torch.nn.Linear(3, 40)).requires_grad_(False)
        x, y = torch.randn(7, 2), torch.randn(7, 40)
        kinds = torch.tensor([0, 1, 2, 3, 4, 1, 0])
        adjacent = torch.tensor([True, False, True, True, False, True])
        terms = search.equations(base, x, y, kinds, adjacent)
        weights = search.WEIGHTS["stops"]
        actual = search.solve(terms, weights, 1, 0.15)

        # Stack the weighted rows and only the four valid differences.
        hidden = base[:-1](x)
        design = torch.cat((hidden, torch.ones(7, 1)), dim=1).double()
        residual = (y - base[-1](hidden)).double()
        w = torch.tensor(weights, dtype=torch.double)[kinds]
        ends = torch.tensor([1, 3, 4, 6])
        def stack(values):
            delta = values[ends] - values[ends - 1]
            return torch.cat((values * w.sqrt()[:, None], delta * w[ends].sqrt()[:, None]))
        h = stack(design)
        gram = h.T @ h + 0.15 * w.sum() * torch.eye(4, dtype=torch.double)
        expected = torch.linalg.solve(gram, h.T @ stack(residual))
        torch.testing.assert_close(actual, expected.float())

        # Changing one solve must leave the cached terms intact for the next.
        uniform = search.solve(terms, search.WEIGHTS["uniform"], 0, 0.005)
        self.assertEqual(search.quantize(base[-1], uniform),
                         ridge.projection(base, x, y, 0.005 * len(x)))
