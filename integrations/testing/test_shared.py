"""CPU regression tests for the shared validation and reporting contracts."""
import unittest

import torch

from ..tools.summaries import describe, summarize
from .cached_fixtures import reference
from .numerical import ATOL, REL_FLOOR, metrics, summarize_reference
from .tensor_metadata import abstract_metadata, metadata


class SharedTests(unittest.TestCase):
    def test_limits_and_nonfinite(self):
        x = torch.tensor([ATOL, 2 * ATOL, float("nan"), float("inf")], dtype=torch.float64)
        row = metrics(x, torch.zeros_like(x))
        self.assertEqual((row["status"], row["violations"], row["finite_pairs"]), ("FAIL", 3, 2))
        self.assertEqual(row["max_rel"], 2 * ATOL / REL_FLOOR)
        self.assertEqual(metrics(x[:1], x[2:3])["reference_nan"], 1)
        with self.assertRaises(ValueError):
            metrics(x, x[:1])

    def test_pool_by_elements(self):
        rows = [dict(id=i, checks={"ref": metrics(torch.ones(n) * i, torch.zeros(n))})
                for i, n in enumerate((1, 3))]
        result = summarize_reference(rows, "ref")
        self.assertEqual(result["mean_abs"], 0.75)
        self.assertAlmostEqual(result["rmse"], 0.75 ** 0.5)

    def test_prefix_and_mask(self):
        v = torch.tensor([2., 6., 999.]).view(1, 1, 3, 1)
        k = torch.zeros_like(v)
        prefill = reference(k[:, :, :2], k, v, 2, True)
        decode = reference(k[:, :, :1], k, v, 2, False)
        self.assertEqual(prefill.dtype, torch.float64)
        self.assertEqual(prefill.flatten().tolist(), [2., 4.])
        self.assertEqual(decode.item(), 4.)

    def test_storage_and_offset(self):
        x = torch.arange(8)
        view = x[1::2]
        self.assertEqual(metadata(x)["storage"], metadata(view)["storage"])
        self.assertNotEqual(metadata(x)["ptr"], metadata(view)["ptr"])
        self.assertEqual(abstract_metadata(view)["offset"], 1)
        self.assertEqual(abstract_metadata(view)["stride"], [2])

    def test_distinct_p95_conventions(self):
        rows = [{"x": i} for i in range(30)]
        self.assertEqual(describe(range(30))["p95"], 28)
        self.assertIsNone(summarize(rows[:-1])["x"]["p95"])
        self.assertAlmostEqual(summarize(rows)["x"]["p95"], 27.55)
