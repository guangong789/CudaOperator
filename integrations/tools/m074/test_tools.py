import random
import tempfile
import unittest
from pathlib import Path

from .matrix import paired
from .stats import complete, indices, interaction, recovery
from .trace import capture, outstanding, union


class ReplayTests(unittest.TestCase):
    def test_ratios(self):
        row = paired([4, 10, 12], [1, 8, 2])
        self.assertEqual(row['median'], 3)
        self.assertEqual(row['ratio_medians'], 5)
        self.assertEqual(row['median_ratio'], 4)
        with self.assertRaises(ValueError):
            paired([1,2],[1])
        with self.assertRaises(ValueError):
            complete([0,2],range(3))

    def test_signs(self):
        self.assertEqual(interaction(10,8,9,5),2)
        self.assertEqual(recovery({'D':-1,'A':-5}),4)

    def test_blocks(self):
        self.assertEqual(indices(random.Random(0),4,2,True),[3,0,3,0])
        self.assertEqual(indices(random.Random(0),4,2,False),[2,3,2,3])

    def test_timestamps(self):
        self.assertEqual(union([(1500,3200),(100,2100),(400,600)]),3.1)
        self.assertEqual(outstanding([100,200,300],2,200),1)

    def test_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'empty.sqlite'
            path.touch()
            with self.assertRaisesRegex(ValueError,'schema'):
                capture(path)
