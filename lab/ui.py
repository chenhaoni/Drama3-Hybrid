"""Windows research launcher. The same planner is enforced by the model loader."""

from .plan import plan, GIB, GPU_HEADROOM, RAM_HEADROOM, SLOTS, LAYERS, MIB, EXPERT, placement
from .device import devices
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox
import psutil

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = {
    "完整输出层与嵌入": "base",
    "仅精简输出层": "head",
    "仅分离输入嵌入": "embed",
    "精简输出层与嵌入": "compact",
}
DARK = "#152c36"
BODY = "#405762"
BG = "#f0f4f4"
TEAL = "#007965"
MUTED = "#506671"
WHITE = "#ffffff"
BLUE = "#496d9e"
AMBER = "#c58b31"
ERROR = "#ae382f"
FONT = "Microsoft YaHei UI"


def read_profile():
    try:
        profile = json.loads((ROOT / "results" / "pilot-hot.json").read_text("utf8"))
        base = json.loads((ROOT / ".local" / "baseline.json").read_text("utf-8-sig"))
        if profile["revision"] != base["revision"]:
            return None
        placement(0, profile["ranking"])
        h = profile["heldout_replay"]
        if h["frames"] <= 0 or h["cases"] <= 0:
            return None
        for key in ("sequential", "ranked"):
            curve = h[key]
            if len(curve) != SLOTS + 1 or curve[0] != 0 or curve[-1] != h["frames"] * LAYERS * 8:
                return None
            if any(type(x) is not int for x in curve) or curve != sorted(curve):
                return None
        return h
    except (ValueError, TypeError, KeyError, OSError):
        return None


def command(name, budget, variant, slots, profile):
    args = [
        "lab.bench",
        name,
        "--workload",
        "single",
        "--budget",
        str(budget),
        "--variant",
        variant,
        "--split-storage",
        "--expert-slots",
        str(slots),
    ]
    if profile:
        args += ["--profile", profile]
    return args


def range_text(intervals):
    return " 或 ".join(
        f"{low:,}–{high:,}" if low != high else f"{low:,}" for low, high in intervals
    )


class App:
    def __init__(
        self,
        root,
        probe=devices,
        settings=ROOT / ".local" / "panel.json",
        memory=lambda: psutil.virtual_memory().available / GIB,
    ):
        self.root = root
        self.probe = probe
        self.memory = memory
        self.ram = 0
        self.proc = None
        self.latest = None
        self.settings = settings
        self.free = None
        root.title("常驻专家配置  ·  语音推理实验室")
        root.configure(bg=BG)
        root.resizable(True, True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.auto = tk.BooleanVar(value=True)
        self.budget = tk.StringVar(value="10")
        self.amount = tk.StringVar(value="768")
        self.variant = tk.StringVar(value=next(iter(LAYOUTS)))
        self.mode = tk.StringVar(value="按层顺序")
        self.profiles = {"按层顺序": None}
        self.replay = read_profile()
        if self.replay:
            self.profiles["中文样本高频优先"] = "pilot-hot"
        if settings and settings.is_file():
            try:
                saved = json.loads(settings.read_text("utf8"))
                if saved["layout"] not in LAYOUTS or saved["mode"] not in self.profiles:
                    raise ValueError()
                plan(float(saved["budget"]), LAYOUTS[saved["layout"]], saved["slots"])
                self.auto.set(saved["slots"] is None)
                self.variant.set(saved["layout"])
                self.mode.set(saved["mode"])
                self.budget.set(str(float(saved["budget"])))
                if not self.auto.get():
                    self.amount.set(str(saved["slots"]))
            except (OSError, ValueError, TypeError, KeyError):
                pass
        # Preserve readable controls on shorter laptop screens and high-DPI desktops.
        viewport = tk.Canvas(root, bg=BG, highlightthickness=0, yscrollincrement=18)
        scrollbar = ttk.Scrollbar(root, orient="vertical", command=viewport.yview)
        viewport.configure(yscrollcommand=scrollbar.set)
        viewport.pack(fill="both", expand=True)
        content = tk.Frame(viewport, bg=BG)
        inner = viewport.create_window(0, 0, window=content, anchor="nw")
        self.viewport = viewport
        self.content = content

        def resize(event=None):
            height = content.winfo_reqheight()
            width = viewport.winfo_width()
            viewport.itemconfigure(inner, width=width)
            viewport.configure(scrollregion=(0, 0, width, height))
            if height > viewport.winfo_height():
                if not scrollbar.winfo_manager():
                    scrollbar.pack(side="right", fill="y", before=viewport)
            else:
                scrollbar.pack_forget()
                viewport.yview_moveto(0)

        def wheel(event):
            if scrollbar.winfo_manager() and event.widget.winfo_class() != "TCombobox":
                viewport.yview_scroll(-int(event.delta / 40), "units")

        head = tk.Frame(content, bg=DARK, padx=26, pady=16)
        head.pack(fill="x")

        def text(box, t, size=10, fg=BODY, bold=False, **kw):
            return tk.Label(
                box,
                text=t,
                font=(FONT, size, "bold" if bold else "normal"),
                bg=box["bg"],
                fg=fg,
                anchor="w",
                justify="left",
                **kw,
            )

        def button(box, t, func, primary=False):
            return tk.Button(
                box,
                text=t,
                command=func,
                relief="flat",
                bd=0,
                padx=14,
                pady=7,
                font=(FONT, 10, "bold"),
                bg=TEAL if primary else "#e2efed",
                fg=WHITE if primary else TEAL,
                activebackground="#b9ddd5",
                cursor="hand2",
            )

        text(head, "常驻专家配置", 17, WHITE, True).pack(anchor="w")
        text(head, "Drama 3   /   原版 FP8   ·   单句基准", 10, "#b7d9d3").pack(
            anchor="w", pady=(4, 0)
        )
        hw = tk.Frame(content, bg=BG)
        hw.pack(fill="x", padx=24, pady=10)
        self.device = text(hw, "正在读取 GPU ...", 10, DARK, True)
        self.device.pack(side="left")
        button(hw, "刷新显存", self.refresh).pack(side="right")
        card = tk.Frame(content, bg=WHITE, padx=20, pady=14)
        card.pack(fill="x", padx=24)
        card.columnconfigure(1, weight=1)
        for i, k in enumerate(["权重预算  (GiB)", "权重布局", "常驻专家总数", "驻留顺序"]):
            text(card, k, 10, DARK, True).grid(row=i, column=0, sticky="w", padx=(0, 22), pady=6)

        def entry(var):
            return tk.Entry(
                card,
                textvariable=var,
                font=("Consolas", 13),
                width=10,
                relief="solid",
                bd=1,
                bg="#fbfcfc",
                fg=DARK,
                disabledforeground=MUTED,
                disabledbackground=BG,
            )

        entry(self.budget).grid(row=0, column=1, sticky="ew", pady=4)
        button(card, "按空闲显存估算", self.fit).grid(row=0, column=2, padx=(12, 0), sticky="e")
        ttk.Combobox(
            card,
            textvariable=self.variant,
            values=list(LAYOUTS),
            state="readonly",
            font=(FONT, 10),
            width=28,
        ).grid(row=1, column=1, columnspan=2, sticky="ew")
        self.count = entry(self.amount)
        self.count.grid(row=2, column=1, sticky="ew", pady=4)
        self.count.bind("<Button-1>", self.manual)
        tk.Checkbutton(
            card,
            text="自动计算",
            variable=self.auto,
            command=self.change_mode,
            bg=WHITE,
            fg=TEAL,
            activebackground=WHITE,
            font=(FONT, 10, "bold"),
        ).grid(row=2, column=2, padx=(12, 0), sticky="e")
        ttk.Combobox(
            card,
            textvariable=self.mode,
            values=list(self.profiles),
            state="readonly",
            font=(FONT, 10),
        ).grid(row=3, column=1, columnspan=2, sticky="ew")
        text(card, "点击总数即可输入 0–10,240。每个约 3.001 MiB，每层仍选 8 个。", 9, MUTED).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(12, 4)
        )
        self.info = text(card, "", 12, TEAL, True)
        self.info.grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 3))
        self.bar = tk.Canvas(card, height=12, bg=BG, highlightthickness=0)
        self.bar.grid(row=6, column=0, columnspan=3, sticky="ew", pady=5)
        self.bar.bind("<Configure>", self.update)
        self.legend = text(card, "", 9, MUTED)
        self.legend.grid(row=7, column=0, columnspan=3, sticky="w")
        self.host = text(card, "", 9, MUTED, wraplength=560)
        self.host.grid(row=8, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.note = text(card, "", 9, MUTED, wraplength=540)
        self.note.grid(row=9, column=0, columnspan=3, sticky="w", pady=(5, 0))
        self.preview = text(card, "", 9, TEAL, True)
        if self.replay:
            self.preview.grid(row=10, column=0, columnspan=3, sticky="w", pady=(5, 0))
        footer = tk.Frame(content, bg=BG)
        footer.pack(fill="both", expand=True, padx=24, pady=(12, 14))
        self.launch = button(footer, "运行单句基准", self.start, True)
        self.launch.pack(side="left")
        self.copy = button(footer, "复制命令", self.copy_cli)
        self.copy.pack(side="left", padx=8)
        self.persist = button(footer, "保存配置", self.save_settings)
        self.persist.pack(side="left")
        self.open = button(footer, "查看结果", self.show)
        self.open.pack(side="right")
        self.status = text(
            content,
            "测试台词「原来你早就知道了。」  ·  Built with Fish Audio",
            9,
            MUTED,
            wraplength=560,
        )
        self.status.pack(fill="x", padx=24, pady=(0, 12))
        for var in [self.budget, self.amount, self.variant, self.mode]:
            var.trace_add("write", self.update)
        self.change_mode()
        self.refresh()
        root.update_idletasks()
        width = content.winfo_reqwidth() + scrollbar.winfo_reqwidth() + 12
        height = min(content.winfo_reqheight() + 4, root.winfo_screenheight() - 112)
        viewport.configure(width=width, height=height)
        root.minsize(width, min(height, 485))
        viewport.bind("<Configure>", resize)
        content.bind("<Configure>", resize)
        root.bind("<MouseWheel>", wheel)
        root.update_idletasks()
        self.timer = self.root.after(500, self.watch)

    def manual(self, event=None):
        if self.auto.get():
            self.auto.set(False)
            self.change_mode()
            return "break"

    def change_mode(self):
        self.count.configure(state="disabled" if self.auto.get() else "normal")
        self.update()
        if not self.auto.get():
            self.count.focus_set()
            self.count.select_range(0, "end")

    def fit(self):
        self.refresh()
        if self.free is not None:
            self.budget.set(str(int(max(0, self.free - GPU_HEADROOM) * 10) / 10))
            self.auto.set(True)
            self.change_mode()

    def refresh(self):
        self.ram = self.memory()
        try:
            name, self.free, total = self.probe()
            self.device.configure(text=f"{name}   ·   可用 {self.free:.1f} / {total:.1f} GiB")
        except (ValueError, OSError, subprocess.SubprocessError):
            self.free = None
            self.device.configure(text="GPU 信息不可用，仍可离线估算。")
        self.update()

    def update(self, *unused):
        self.bar.delete("all")
        self.config = None
        self.launch.configure(state="disabled")
        self.copy.configure(state="disabled")
        self.persist.configure(state="disabled")
        try:
            raw = self.amount.get().strip()
            if not self.auto.get() and not (raw.isascii() and raw.isdigit() and len(raw) <= 5):
                raise ValueError("请输入 0 到 10240 的整数。")
            try:
                budget = float(self.budget.get())
            except ValueError:
                raise ValueError("请填写显存预算，单位 GiB。") from None
            p = plan(budget, LAYOUTS[self.variant.get()], None if self.auto.get() else int(raw))
            if self.auto.get() and self.amount.get() != str(p.slots):
                self.amount.set(str(p.slots))
            w = self.bar.winfo_width()
            at = 0
            for b, color in [(p.dense, BLUE), (p.expert_bytes, TEAL), (p.pool, AMBER)]:
                self.bar.create_rectangle(
                    w * at / p.budget, 0, w * (at + b) / p.budget, 12, fill=color, width=0
                )
                at += b
            self.info.configure(
                text=f"常驻 {p.slots:,} 个   ·   最多 {p.max_slots:,} 个   ·   预计 {p.used / GIB:.3f} GiB",
                fg=TEAL,
            )
            self.legend.configure(
                text=f"其他权重 {p.dense / GIB:.2f}   ·   专家 {p.expert_bytes / GIB:.2f}   ·   暂存 {p.pool / GIB:.2f}   ·   预算余量 {(p.budget - p.used) / GIB:.2f} GiB"
            )
            self.config = (budget, p.variant, p.slots, self.profiles[self.mode.get()])
            self.copy.configure(state="normal")
            self.persist.configure(state="normal")
            ranked = bool(self.config[-1])
            if self.replay:
                total = self.replay["frames"] * LAYERS * 8
                hit = self.replay["ranked" if ranked else "sequential"][p.slots]
                upload = (total - hit) / self.replay["frames"] * EXPERT / MIB
                self.preview.configure(
                    text=f"{self.replay['cases']} 句离线回放   ·   解码命中 {hit / total:.1%}   ·   每帧上传约 {upload:.1f} MiB"
                )
            need_v, need_r = p.minimum_free(ranked, split=True)
            host_msg = f"内存可用 {self.ram:.1f} GiB   ·   专家与输入表 {p.cpu_weights(ranked, split=True) / GIB:.2f} GiB"
            if self.free is not None:
                allowed = range_text(p.split_ranges(self.free, self.ram))
                host_msg += (
                    f"\n当前可选范围  {allowed} 个"
                    if allowed
                    else "\n当前预算和空闲资源下没有可启动的配置。"
                )
            self.host.configure(text=host_msg)
            fits = self.free is not None and self.free >= need_v and self.ram >= need_r
            if self.free is None:
                msg = "无法确认可用显存。可离线计算和保存配置。"
            elif self.free < need_v:
                msg = f"可用显存不足，含余量需要 {need_v:.2f} GiB。可减少常驻总数或更换权重布局。"
            elif self.ram < need_r:
                msg = f"可用内存不足，含余量需 {need_r:.2f} GiB。显存允许时可增加常驻总数。"
            else:
                msg = f"测试另留 {GPU_HEADROOM} GiB 显存、{RAM_HEADROOM} GiB 内存。实际峰值以测量为准。"
            self.note.configure(text=msg, fg=MUTED if fits else ERROR)
            if fits and self.proc is None:
                self.launch.configure(state="normal")
        except ValueError as ex:
            if self.auto.get() and self.amount.get():
                self.amount.set("")
            self.info.configure(text="配置暂不可用", fg=ERROR)
            self.legend.configure(text="")
            self.host.configure(text="")
            self.preview.configure(text="")
            self.note.configure(text=str(ex), fg=ERROR)

    def cli(self):
        return command("ui_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"), *self.config)

    def save_settings(self):
        if self.config is None or self.settings is None:
            return
        data = dict(
            layout=self.variant.get(),
            mode=self.mode.get(),
            budget=self.config[0],
            slots=None if self.auto.get() else self.config[2],
        )
        try:
            tmp = self.settings.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
            tmp.replace(self.settings)
            self.status.configure(
                text="配置已保存在本机。下次打开会恢复设置，测试仍需手动启动。", fg=TEAL
            )
        except OSError as ex:
            messagebox.showerror("无法保存", str(ex))

    def copy_cli(self):
        if self.config is None:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(".\\run.ps1 " + " ".join(self.cli()))
        self.status.configure(text="已复制命令。请在 engine-lab 目录的 PowerShell 中运行。")

    def start(self):
        self.refresh()
        if self.config is None or self.launch["state"] == "disabled" or self.proc is not None:
            return
        cmd = self.cli()
        self.latest = ROOT / "runs" / cmd[1]
        self.log = self.latest.with_suffix(".log")
        try:
            with self.log.open("xb") as f:
                self.proc = subprocess.Popen(
                    [
                        str(ROOT / ".venv" / "Scripts" / "python.exe"),
                        "-E",
                        "-s",
                        "-B",
                        "-X",
                        "utf8",
                        "-u",
                        "-m",
                        *cmd,
                    ],
                    cwd=ROOT,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        except OSError as ex:
            messagebox.showerror("无法启动", str(ex))
            return
        self.launch.configure(state="disabled")
        self.status.configure(
            text=f"正在测试 {self.config[2]:,} 个常驻专家，首次加载可能需要几分钟。", fg=TEAL
        )

    def watch(self):
        if self.proc is not None and self.proc.poll() is not None:
            code = self.proc.returncode
            self.proc = None
            try:
                if code:
                    raise RuntimeError(f"exit {code}")
                result = json.loads((self.latest / "report.json").read_text("utf8"))
                c = result["cases"][0]
                self.status.configure(
                    text=f"实驻 {result['slot_plan']['slots']:,} 个   ·   自回归 {c['ar_s']:.2f} 秒   ·   音频 {c['audio_s']:.2f} 秒   ·   含加载 {result['total_to_last_wav_s']:.1f} 秒   ·   {c['finish']}",
                    fg=TEAL if c["finish"] == "eos" else ERROR,
                )
            except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
                self.status.configure(
                    text=f"测试未完成，请查看 runs 下的 {self.log.name}", fg=ERROR
                )
            self.refresh()
        self.timer = self.root.after(500, self.watch)

    def show(self):
        path = self.latest if self.latest and self.latest.exists() else ROOT / "runs"
        if (
            self.latest
            and self.proc is None
            and not (self.latest / "report.json").is_file()
            and self.log.is_file()
        ):
            path = self.log
        os.startfile(str(path))

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno(
                "关闭面板", "单句基准仍在运行。关闭面板后，测试将继续并保存结果。是否关闭？"
            ):
                return
        self.root.after_cancel(self.timer)
        self.root.destroy()


if __name__ == "__main__":
    ctypes.windll.user32.SetProcessDPIAware()
    window = tk.Tk()
    App(window)
    window.mainloop()
