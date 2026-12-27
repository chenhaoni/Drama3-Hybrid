from lab.cache import belady, brute, lru, fixed_misses
import unittest
from itertools import product, combinations
import random


class CacheTest(unittest.TestCase):
    def test_group_order(self):
        # With bypass, Belady serves 3 in staging without evicting 1.
        for fn, expected in ((belady, 3), (lru, 4)):
            self.assertEqual(fn([[1, 2], [2, 3], [2, 1]], 2), expected)
            self.assertEqual(fn([[2, 1], [3, 2], [1, 2]], 2), expected)
            self.assertEqual(fn([[1, 2], [1, 2]], 1), 3)
            self.assertEqual(fn([[1, 2], [1, 2]], 0), 4)
        self.assertEqual(fixed_misses([[1, 2], [2, 1]], {2}), 3)
        self.assertEqual(lru([[1, 2], [1, 2]], 1, [1]), 3)

    def test_exhaustive(self):
        alphabet = [g for k in (1, 2) for g in combinations(range(3), k)]
        for groups in product(alphabet, repeat=4):
            for k in range(4):
                opt = belady(groups, k)
                self.assertEqual(opt, brute(groups, k))
                self.assertLessEqual(opt, lru(groups, k))

    def test_variable(self):
        rng = random.Random(801)
        for _ in range(250):
            groups = [rng.sample(range(6), rng.randint(0, 5)) for _ in range(8)]
            k = rng.randrange(7)
            opt = belady(groups, k)
            self.assertEqual(opt, brute(groups, k))
            self.assertLessEqual(opt, lru(groups, k, range(k // 2)))
