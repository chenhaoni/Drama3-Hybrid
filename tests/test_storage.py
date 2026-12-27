"""Pure budget and mapping tests, including noncontiguous feasible regions."""

from itertools import combinations
import unittest

from lab.plan import BANK, DENSE, EXPERT, GIB, SLOTS, bank_locations, plan


class StorageTest(unittest.TestCase):
    def test_partial_bank_bijection(self):
        for size in range(2, 9):
            for count in range(1, size):
                for hot in combinations(range(size), count):
                    pairs = bank_locations(hot, size)
                    self.assertEqual(len(set(pairs)), size)
                    self.assertEqual(
                        [i for i, (device, _) in enumerate(pairs) if device], list(hot)
                    )
                    self.assertEqual([n for d, n in pairs if d], list(range(count)))
                    self.assertEqual([n for d, n in pairs if not d], list(range(size - count)))
        for ids in ([], [3, 0], [1, 1], [True], [-1], [8], range(8)):
            with self.assertRaises(ValueError):
                bank_locations(ids, 8)

    def test_one_more_in_vram_means_one_less_in_ram(self):
        for variant in ("base", "head", "embed", "compact"):
            empty = plan(45, variant, 0).cpu_weights(split=True)
            for slots in (0, 1, 8, 255, 256, 257, 801, 1360, SLOTS - 1, SLOTS):
                p = plan(45, variant, slots)
                for ranked in (True, False):
                    self.assertEqual(p.cpu_weights(ranked, split=True) + p.expert_bytes, empty)

    def test_ranges_match_exhaustive_search(self):
        full = (DENSE + SLOTS * EXPERT) / GIB
        self.assertEqual(plan(full).split_ranges(45, 80), [(0, SLOTS - BANK), (SLOTS, SLOTS)])
        for budget, variant, free_gpu, free_ram in (
            (10, "base", 12, 64),
            (10, "compact", 15, 33),
            (12, "head", 10, 32),
            (12, "embed", 14, 34),
            (45, "base", 45, 6),
            (45, "compact", 45, 6),
            (full, "base", full + 3, 64),
            (full + 2, "base", 45, 64),
        ):
            actual = plan(budget, variant).split_ranges(free_gpu, free_ram)
            expected = []
            for n in range(SLOTS + 1):
                try:
                    need_gpu, need_host = plan(budget, variant, n).minimum_free(split=True)
                except ValueError:
                    continue
                if need_gpu <= free_gpu and need_host <= free_ram:
                    expected.append(n)
            self.assertEqual(expected, [i for a, b in actual for i in range(a, b + 1)])

    def test_small_viewport_and_manual_count(self):
        from lab.ui import App, tk

        root = tk.Tk()
        root.withdraw()
        a = App(root, lambda: ("Test", 15, 16), settings=None, memory=lambda: 33)
        self.addCleanup(a.close)
        root.overrideredirect(True)
        root.attributes("-alpha", 0.0)
        root.geometry("700x490")
        root.deiconify()
        a.variant.set("精简输出层与嵌入")
        a.manual()
        a.amount.set("0")
        root.update()
        self.assertIn("内存不足", a.note["text"])
        self.assertEqual(a.launch["state"], "disabled")
        self.assertIn("当前可选范围", a.host["text"])
        a.amount.set("1360")
        root.update()
        self.assertEqual(a.launch["state"], "normal")
        self.assertIn("--split-storage", a.cli())
        a.viewport.yview_moveto(1)
        root.update()
        self.assertAlmostEqual(a.viewport.yview()[1], 1, delta=0.03)
        self.assertLessEqual(
            a.launch.winfo_rooty() + a.launch.winfo_height(),
            root.winfo_rooty() + root.winfo_height(),
        )
