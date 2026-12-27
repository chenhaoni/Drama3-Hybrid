import unittest
from lab.plan import DENSE, EXPERT, FULL_EMBED, GIB, SAVING, SLOTS, placement, plan
from pathlib import Path
from tempfile import TemporaryDirectory


class TestPlan(unittest.TestCase):
    def test_exact(self):
        for count in (0, 1, 7, 8, 255, 256, 257, 801, 812, 4001, 10239, 10240):
            parts = placement(count)
            self.assertEqual(len(parts), 40)
            self.assertEqual(sum(map(len, parts)), count)
            self.assertEqual(plan(45, "base", count).expert_bytes, count * EXPERT)
        self.assertEqual(len(placement(801)[3]), 33)
        self.assertEqual(plan(10).slots, 812)
        self.assertEqual(plan(10, "compact").slots, 1458)
        self.assertEqual(plan(10, "head").slots, 1135)
        self.assertEqual(plan((DENSE + SLOTS * EXPERT) / GIB).pool, 0)

    def test_boundaries(self):
        for invalid in (-1, 10241, 0.5, True):
            with self.assertRaises(ValueError):
                plan(60, "base", invalid)
        for budget in (float("nan"), float("inf"), -10, 0, 1, 7.61):
            with self.assertRaises(ValueError):
                plan(budget)
        with self.assertRaises(ValueError):
            plan(10, "base", 813)
        with self.assertRaises(ValueError):
            placement(5, [0] * SLOTS)
        for variant in SAVING:
            for i in range(80, 361):
                p = plan(i / 10, variant)
                self.assertLessEqual(p.used, p.budget)
                if p.slots < SLOTS:
                    with self.assertRaises(ValueError):
                        plan(i / 10, variant, p.slots + 1)

    def test_partial(self):
        rank = list(range(SLOTS))[::-1]
        parts = placement(3, rank)
        self.assertEqual(parts[-1], [253, 254, 255])

    def test_cpu_footprint(self):
        p = plan(10, "compact", 801)
        self.assertEqual(p.cpu_weights(), 37 * 256 * EXPERT + FULL_EMBED)
        self.assertEqual(p.cpu_weights(True), 40 * 256 * EXPERT + FULL_EMBED)
        self.assertEqual(plan(45, "base", 10240).cpu_weights(True), 0)
        self.assertGreater(p.minimum_free(True)[1], p.minimum_free(False)[1])


class TestUI(unittest.TestCase):
    def test_entry_changes_command(self):
        import tkinter as tk
        from lab.ui import App

        root = tk.Tk()
        root.withdraw()
        a = App(root, lambda: ("Test", 19, 24), settings=None, memory=lambda: 64)
        self.addCleanup(a.close)
        self.assertEqual(a.config, (10, "base", 812, None))
        # Tk drops synthetic mouse events for withdrawn widgets.
        root.overrideredirect(True)
        root.attributes("-alpha", 0.0)
        root.deiconify()
        root.update()
        a.count.event_generate("<Button-1>")
        root.withdraw()
        self.assertFalse(a.auto.get())
        self.assertEqual(a.count["state"], "normal")
        a.amount.set("801")
        self.assertEqual(a.cli()[-2:], ["--expert-slots", "801"])
        a.amount.set("813")
        self.assertIsNone(a.config)
        a.amount.set("0")
        self.assertEqual(a.cli()[-1], "0")
        a.amount.set("eight")
        self.assertIsNone(a.config)
        a.fit()
        self.assertEqual(a.config, (16, "base", 2860, None))

    def test_presets_and_headroom(self):
        from lab.ui import App, tk

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        file = Path(directory.name) / "settings.json"

        def panel(gpu, ram):
            root = tk.Tk()
            root.withdraw()
            return App(root, lambda: ("Test", gpu, 24), settings=file, memory=lambda: ram)

        a = panel(19, 64)
        a.manual()
        a.amount.set("1360")
        a.variant.set("精简输出层与嵌入")
        self.assertEqual(a.launch["state"], "normal")
        a.persist.invoke()
        a.close()
        b = panel(12, 64)
        self.assertEqual(b.config, (10, "compact", 1360, None))
        self.assertEqual(b.launch["state"], "disabled")
        self.assertIn("显存不足", b.note["text"])
        self.assertIsNone(b.proc)
        b.amount.set("1")
        self.assertEqual(b.launch["state"], "normal")
        b.close()
        c = panel(19, 26)
        self.assertIn("内存不足", c.note["text"])
        self.assertEqual(c.launch["state"], "disabled")
        c.auto.set(True)
        c.change_mode()
        c.persist.invoke()
        c.close()
        d = panel(19, 64)
        self.assertTrue(d.auto.get())
        self.assertEqual(d.config, (10, "compact", 1458, None))
        d.close()
        file.write_text("invalid json", "utf8")
        e = panel(19, 64)
        self.assertEqual(e.config, (10, "base", 812, None))
        e.close()
