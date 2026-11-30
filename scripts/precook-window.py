#!/usr/bin/env python3
import argparse
import collections
import datetime
import math
import os
import re
import subprocess
import sys
import time

os.environ.setdefault("GSK_RENDERER", "cairo")

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Graphene", "1.0")
from gi.repository import Adw, Gdk, Gio, GLib, Graphene, Gtk, Pango, PangoCairo

PAUSE_BELOW_GIB = 12
RESUME_ABOVE_GIB = 14
WINDOW_RATE = 600
CHART_SPAN = 1800
CLOSE_DELAY = 10

# kyty --precompile-shaders output (PipelineCache::Precompile, pipelineSerialization.cpp):
# a start line, a progress line every 5 s, cache saves, then one final summary.
TICK_RE = re.compile(r"Shader precompile: (\d+) s: modules (\d+)/(\d+), pipelines (\d+)/(\d+)")
START_RE = re.compile(
    r"Shader precompile: (\d+) modules to translate, (\d+) modules in the store, "
    r"(\d+) pipelines known, (\d+) threads")
FINAL_RE = re.compile(
    r"Shader precompile: (done|interrupted) in ([\d.]+) s \(([\d.]+) s translating\): (\d+) modules "
    r"translated \((\d+) got a new id\), (\d+) failed to translate, (\d+) modules were stored before; "
    r"(\d+) pipelines created of (\d+) graphics and (\d+) compute, (\d+) failed, (\d+) recipe")
INTERRUPT_RE = re.compile(r"Shader precompile: interrupted; saving")
FAILED_RE = re.compile(r"Shader precompile: translation failed: (.*)")
SAVED_RE = re.compile(r"Vulkan pipeline cache: saved ([\d.]+) MB")
PAUSE_LINE_RE = re.compile(r"^(\d\d):(\d\d):(\d\d) (.*)$")

STEP_TITLES = {"small": "precompile", "big": "kyty --precompile-shaders"}


def fint(n):
    return f"{int(round(n)):,}"


def fdec(x, digits=1):
    return f"{x:.{digits}f}"


def fdur(sec):
    sec = int(round(sec))
    if sec >= 3600:
        return f"{sec // 3600} h {sec % 3600 // 60:02d} min"
    if sec >= 60:
        return f"{sec // 60} min {sec % 60:02d} s"
    return f"{sec} s"


def fdur_short(sec):
    sec = int(round(sec))
    if sec >= 3600:
        return f"{sec // 3600} h {sec % 3600 // 60:02d}"
    if sec >= 90:
        return f"{round(sec / 60)} min"
    return f"{sec} s"


def fclock(ts):
    now = datetime.datetime.now()
    then = datetime.datetime.fromtimestamp(ts)
    text = then.strftime("%H:%M")
    if then.date() != now.date():
        text += " (tomorrow)" if then.date() > now.date() else ""
    return text


def proc_stat(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            raw = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    right = raw.rfind(")")
    fields = raw[right + 2:].split()
    return fields


def pid_alive(pid):
    fields = proc_stat(pid)
    return fields is not None and fields[0] != "Z"


def proc_start_time(pid):
    fields = proc_stat(pid)
    if not fields:
        return None
    try:
        with open("/proc/stat") as f:
            btime = next(int(l.split()[1]) for l in f if l.startswith("btime"))
        return btime + int(fields[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, StopIteration, IndexError, ValueError):
        return None


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                out[key] = int(rest.split()[0]) * 1024
    except OSError:
        pass
    return out


def find_precache_pid(work):
    work = os.path.realpath(work).encode()
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as f:
                args = f.read().split(b"\0")
        except OSError:
            continue
        if args and os.path.basename(args[0]).startswith(b"kyty") and b"--precompile-shaders" in args:
            return int(name)
    return None


class Pass:
    def __init__(self):
        self.samples = []
        self.totals = None
        self.done = False
        self.workers = None
        self.summary = None
        self.saved = None
        self.restored = None
        self.max_compute = 0
        self.max_graphics = 0
        self.compute_done = 0
        self.graphics_done = 0
        self.events = collections.deque(maxlen=80)
        self.seen = False
        self.interrupted = False

    def feed(self, line):
        self.seen = True
        # The upstream progress line carries the totals: modules/pipelines done of a total.
        # It is folded into the legacy sample shape (queue lengths decrease as work completes);
        # the per-stage split and in-flight count the old driver printed do not exist upstream.
        m = TICK_RE.search(line)
        if m:
            t, md, mt, pd, pt = (int(x) for x in m.groups())
            s = (t, max(0, mt - md), 0, max(0, pt - pd), 0, 0, md, pd)
            self.totals = (md, mt, pd, pt)
            if self.samples:
                self.event_from(self.samples[-1], s)
            self.samples.append(s)
            return
        m = START_RE.search(line)
        if m:
            modules, stored, pipelines, threads = (int(x) for x in m.groups())
            self.totals = (0, modules, 0, pipelines)
            self.workers = (threads, threads)
            self.restored = (stored, 0)
            if stored:
                self.events.append((0, "disk", f"{fint(stored)} modules already in the store"))
            return
        m = FINAL_RE.search(line)
        if m:
            if self.summary:
                return
            state, secs, translating, modules, _new, failed_t, stored, created, gfx, comp, failed_p, _lack = m.groups()
            self.done = True
            self.interrupted = state == "interrupted" or int(failed_t) > 0 or int(failed_p) > 0
            self.summary = (float(secs), int(modules), 0)
            note = f" ({state})" if state == "interrupted" else ""
            self.events.append((float(secs), "end",
                                f"Finished{note}: {fint(int(modules))} modules, {fint(int(created))} pipelines "
                                f"({fint(int(gfx))} graphics, {fint(int(comp))} compute) in {fdur(float(secs))}"))
            if int(failed_t) or int(failed_p):
                self.events.append((float(secs), "warn",
                                    f"{failed_t} module(s) failed to translate, {failed_p} pipeline(s) failed"))
            return
        m = INTERRUPT_RE.search(line)
        if m:
            self.done = True
            self.interrupted = True
            t = self.samples[-1][0] if self.samples else 0
            self.events.append((t, "warn", "Interrupted: saving what is done"))
            return
        m = FAILED_RE.search(line)
        if m:
            t = self.samples[-1][0] if self.samples else 0
            self.events.append((t, "warn", f"Translation failed: {m.group(1).strip()[:80]}"))
            return
        m = SAVED_RE.search(line)
        if m:
            self.saved = float(m.group(1))
            t = self.samples[-1][0] if self.samples else 0
            self.events.append((t, "disk", f"Vulkan cache saved: {fdec(float(m.group(1)))} MB"))
            return

    def event_from(self, prev, cur):
        dm = cur[6] - prev[6]
        dp = cur[7] - prev[7]
        if dm <= 0 and dp <= 0:
            return
        dc = max(0, prev[2] - cur[2])
        dg = max(0, (prev[1] - prev[2]) - (cur[1] - cur[2]))
        parts = []
        if dm > 0:
            parts.append(f"+{dm} module{'s' if dm > 1 else ''}")
        if dp > 0:
            parts.append(f"+{dp} pipeline{'s' if dp > 1 else ''}")
        span = cur[0] - prev[0]
        tail = ""
        if dm > 0 and span > 0 and cur[4] > 0:
            tail = f"  ·  ≈ {fdec(cur[4] * span / dm)} s/module"
        self.events.append((cur[0], "batch", "  ·  ".join(parts) + tail))


def rate(hist, index, window=WINDOW_RATE):
    if len(hist) < 2:
        return None
    latest = hist[-1]
    first = next(h for h in hist if latest[0] - h[0] <= window)
    gone = first[index] - latest[index]
    span = latest[0] - first[0]
    return gone / span if gone > 0 and span > 0 else None


def best_rate(hist, index, span=120):
    best = None
    j = 0
    for i in range(len(hist)):
        while hist[i][0] - hist[j][0] > span:
            j += 1
        if hist[i][0] - hist[j][0] >= span / 2:
            gone = hist[j][index] - hist[i][index]
            if gone > 0:
                r = gone / (hist[i][0] - hist[j][0])
                best = r if best is None or r > best else best
    return best


def done_rate(series, window=1200):
    if len(series) < 2:
        return None
    latest = series[-1]
    first = next(s for s in series if latest[0] - s[0] <= window)
    gone = latest[1] - first[1]
    span = latest[0] - first[0]
    return gone / span if gone > 0 and span > 0 else None


class Category:
    def __init__(self, key, title):
        self.key = key
        self.title = title
        self.done = 0
        self.total = 0
        self.queued = 0
        self.rate = None
        self.eta = None
        self.note = ""

    @property
    def fraction(self):
        return min(1.0, self.done / self.total) if self.total else 0.0


class Metrics:
    pass


def compute_metrics(passes, step, small_done):
    p = passes[step]
    if not p.samples:
        return None
    m = Metrics()
    m.step = step
    m.last = p.samples[-1]
    t, queued, compute_q, pipes_q, running, scan, mods, pipes = m.last
    graphics_q = queued - compute_q
    hist = [(s[0], s[2], s[1] - s[2], s[3]) for s in p.samples]
    cr = rate(hist, 1)
    gr = best_rate(hist, 2) or rate(hist, 2)
    totals = p.totals
    mod_total = totals[1] if totals else mods + queued
    pipe_total = totals[3] if totals else pipes + pipes_q
    mod_done = totals[0] if totals else mods
    pipe_done = totals[2] if totals else pipes
    pipe_done = max(pipe_done, pipes) if totals and totals[2] < pipes else pipe_done
    pdone_series = [(s[0], s[7]) for s in p.samples]
    pr = done_rate(pdone_series)

    gfx = Category("graphics", "Shader modules")
    gfx.done = mod_done
    gfx.total = mod_total
    gfx.queued = max(0, mod_total - mod_done)
    gfx.rate = gr
    gfx.eta = 0 if gfx.queued == 0 else (gfx.queued / gr if gr else None)
    pip = Category("pipelines", "Pipelines")
    pip.total = pipe_total
    pip.done = min(pipe_done, pipe_total)
    pip.queued = pipes_q
    left = max(0, pipe_total - pipe_done)
    pip.rate = pr
    pip.eta = 0 if left == 0 else (left / pr if pr else None)
    m.cats = [gfx, pip]
    m.pipelines_left = left
    modules_eta_missing = bool(gfx.queued) and gfx.eta is None
    if modules_eta_missing:
        m.eta = None
    else:
        m.eta = gfx.eta if gfx.queued else pip.eta
    if p.done:
        m.eta = 0
    m.mod_done, m.mod_total, m.pipe_done, m.pipe_total = mod_done, mod_total, pipe_done, pipe_total
    m.finished = mod_done + pipe_done
    m.total = mod_total + pipe_total
    m.running = running
    m.t = t
    m.rate_items = None
    both = [(s[0], s[6] + s[7]) for s in p.samples]
    m.rate_items = done_rate(both, 300)
    frac = (m.finished / m.total) if m.total else 0.0
    m.pct = min(1.0, frac)
    if p.done and not p.interrupted:
        m.pct = 1.0
    m.running = None  # the upstream output does not count the compiles in flight
    return m


def series_rates(sample_list, span=CHART_SPAN, window=60):
    if len(sample_list) < 3:
        return []
    end = sample_list[-1][0]
    out = []
    j = 0
    for i, s in enumerate(sample_list):
        if end - s[0] > span:
            continue
        while sample_list[i][0] - sample_list[j][0] > window:
            j += 1
        k = j
        if k == i:
            continue
        dt = sample_list[i][0] - sample_list[k][0]
        if dt < window / 2:
            continue
        a, b = sample_list[k], sample_list[i]
        comp = max(0.0, (a[2] - b[2]) * 60 / dt)
        gfx = max(0.0, ((a[1] - a[2]) - (b[1] - b[2])) * 60 / dt)
        pip = max(0.0, (b[7] - a[7]) * 60 / dt)
        out.append((s[0] - end, comp, gfx, pip))
    return out


class LogTail:
    def __init__(self, path, min_mtime=None):
        self.path = path
        self.min_mtime = min_mtime
        self.pos = 0
        self.rest = b""
        self.ino = None

    def poll(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return []
        if self.min_mtime is not None and st.st_mtime < self.min_mtime:
            return []
        if self.ino != st.st_ino or st.st_size < self.pos:
            self.ino = st.st_ino
            self.pos = 0
            self.rest = b""
        if st.st_size == self.pos:
            return []
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(8 << 20)
        except OSError:
            return []
        self.pos += len(data)
        data = self.rest + data
        lines = data.split(b"\n")
        self.rest = lines.pop()
        return [l.decode("utf-8", "replace") for l in lines]


class LiveSource:
    demo = False

    def __init__(self, work, pid):
        self.work = work
        start = proc_start_time(pid)
        floor = None if start is None else start - 5
        self.tails = {"big": LogTail(os.path.join(work, "precompile.log"), floor)}
        self.speed = 1.0

    def poll(self):
        out = []
        for part, tail in self.tails.items():
            out.extend((part, l) for l in tail.poll())
        return out

    def finished(self):
        return False


class DemoSource:
    demo = True

    def __init__(self, work, speed):
        self.speed = speed
        self.queue = []
        offset = 0.0
        for part in ("big",):
            path = os.path.join(work, "precompile.log")
            try:
                with open(path, "rb") as f:
                    lines = f.read().decode("utf-8", "replace").splitlines()
            except OSError:
                continue
            t = 0.0
            last = 0.0
            for l in lines:
                m = TICK_RE.search(l)
                if m:
                    t = float(m.group(1))
                    last = t
                self.queue.append((offset + t, part, l))
            offset += last + 2.0
        self.total = offset
        self.index = 0
        self.t0 = time.monotonic()

    def sim_time(self):
        return (time.monotonic() - self.t0) * self.speed

    def poll(self):
        now = self.sim_time()
        out = []
        while self.index < len(self.queue) and self.queue[self.index][0] <= now:
            _, part, line = self.queue[self.index]
            out.append((part, line))
            self.index += 1
        return out

    def finished(self):
        return self.index >= len(self.queue)


def translate_reason(text):
    text = text.replace("jeu lancé", "game started")
    return re.sub(r"mémoire disponible (\d+) Gio", r"available memory \1 GiB", text)


class PauseLog:
    def __init__(self, path):
        self.path = path
        self.sig = None
        self.entries = []

    def refresh(self):
        try:
            st = os.stat(self.path)
        except OSError:
            self.entries = []
            return
        sig = (st.st_mtime_ns, st.st_size)
        if sig == self.sig:
            return
        self.sig = sig
        out = []
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = PAUSE_LINE_RE.match(line.rstrip("\n"))
                    if not m:
                        continue
                    sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                    out.append((sec, f"{m.group(1)}:{m.group(2)}:{m.group(3)}", m.group(4)))
        except OSError:
            pass
        self.entries = out

    def summary(self, step):
        self.refresh()
        suspended_at = None
        reason = ""
        count = 0
        total = 0
        last_label = ""
        resume_note = ""
        for sec, label, text in self.entries:
            if f"passe {step}" not in text:
                continue
            if "suspendue" in text:
                if suspended_at is None:
                    suspended_at = sec
                    count += 1
                    reason = translate_reason(text.split(" : passe")[0])
                    last_label = label
            elif "reprise" in text and suspended_at is not None:
                dur = sec - suspended_at
                total += dur + 86400 if dur < 0 else dur
                suspended_at = None
                resume_note = translate_reason(text)
                last_label = label
        return {"count": count, "total": total, "suspended_at": suspended_at, "reason": reason,
                "last": last_label, "resume": resume_note}


MILESTONES_STATIC = [
    ("pct25", "A quarter of the work done", lambda m: m.pct_global >= 0.25),
    ("pct50", "Half of the work done", lambda m: m.pct_global >= 0.5),
    ("pct75", "Three quarters of the work done", lambda m: m.pct_global >= 0.75),
    ("pct90", "Only 10% of the work left", lambda m: m.pct_global >= 0.9),
]


def milestone_defs(m):
    defs = []
    for c in m.cats:
        label = c.title.lower()
        if c.total >= 20:
            defs.append((f"{m.step}-{c.key}-50", f"Half of the {label} done", c.fraction >= 0.5, f"{fint(max(0, c.total // 2 - c.done))} more for half"))
            defs.append((f"{m.step}-{c.key}-90", f"90% of the {label} done", c.fraction >= 0.9, f"{fint(max(0, math.ceil(c.total * 0.9) - c.done))} more for 90%"))
            defs.append((f"{m.step}-{c.key}-100", f"All {label} done", c.total > 0 and c.done >= c.total, f"{fint(max(0, c.total - c.done))} left"))
    for key, text, test in MILESTONES_STATIC:
        defs.append((key, text, test(m), ""))
    if m.step == "big":
        for secs, label in ((1800, "30 minutes to go"), (600, "10 minutes to go"), (300, "5 minutes to go"), (60, "1 minute to go")):
            ok = m.eta is not None and m.eta <= secs
            defs.append((f"eta{secs}", label, ok, f"≈ {fdur_short(m.eta)} left" if m.eta is not None else ""))
    return defs


def read_status(path):
    if not path:
        return ""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def palette(dark):
    if dark:
        return {"compute": (0.384, 0.627, 0.918), "graphics": (0.341, 0.890, 0.537), "pipelines": (1.0, 0.745, 0.435),
                "warn": (0.929, 0.200, 0.231), "ok": (0.341, 0.890, 0.537), "mid": (0.965, 0.761, 0.067),
                "grid": (1, 1, 1, 0.09), "soft": (1, 1, 1, 0.16)}
    return {"compute": (0.110, 0.443, 0.847), "graphics": (0.149, 0.635, 0.412), "pipelines": (0.902, 0.380, 0.0),
            "warn": (0.753, 0.110, 0.157), "ok": (0.149, 0.635, 0.412), "mid": (0.898, 0.647, 0.04),
            "grid": (0, 0, 0, 0.10), "soft": (0, 0, 0, 0.12)}


def css_for(dark):
    if dark:
        c, g, p, w = "@blue_3", "@green_3", "@orange_3", "@red_3"
        card = "alpha(@window_fg_color, 0.06)"
        border = "alpha(@window_fg_color, 0.10)"
    else:
        c, g, p, w = "@blue_4", "@green_5", "@orange_4", "@red_4"
        card = "@card_bg_color"
        border = "alpha(black, 0.12)"
    return f"""
.pc-card {{ background: {card}; border: 1px solid {border}; border-radius: 14px; padding: 12px 16px; }}
.pc-big-pct {{ font-size: 46px; font-weight: 800; font-feature-settings: "tnum"; letter-spacing: -1px; }}
.pc-eta {{ font-size: 22px; font-weight: 700; font-feature-settings: "tnum"; }}
.pc-kicker {{ font-size: 11px; font-weight: 700; letter-spacing: 1.2px; opacity: 0.6; }}
.pc-section {{ font-size: 12px; font-weight: 700; letter-spacing: 1.1px; opacity: 0.65; }}
.pc-num {{ font-feature-settings: "tnum"; }}
.pc-counter {{ font-size: 30px; font-weight: 800; font-feature-settings: "tnum"; }}
.pc-tile-num {{ font-size: 34px; font-weight: 800; font-feature-settings: "tnum"; }}
.pc-chip {{ background: alpha(@accent_bg_color, 0.22); color: @accent_color; border-radius: 99px; padding: 3px 12px; font-weight: 700; font-size: 12px; }}
.pc-chip-demo {{ background: alpha({p}, 0.25); color: {p}; border-radius: 99px; padding: 3px 12px; font-weight: 800; font-size: 12px; }}
.pc-chip-bad {{ background: alpha({w}, 0.22); color: {w}; border-radius: 99px; padding: 3px 12px; font-weight: 800; font-size: 12px; }}
.pc-chip-ok {{ background: alpha({g}, 0.22); color: {g}; border-radius: 99px; padding: 3px 12px; font-weight: 800; font-size: 12px; }}
.pc-good {{ color: {g}; }}
.pc-bad {{ color: {w}; }}
.pc-event {{ font-feature-settings: "tnum"; font-size: 13px; }}
.pc-dim {{ opacity: 0.62; }}
.pc-cat-title {{ font-weight: 700; font-size: 15px; }}
progressbar.pc-bar trough {{ min-height: 10px; border-radius: 99px; }}
progressbar.pc-bar progress {{ min-height: 10px; border-radius: 99px; }}
progressbar.pc-bar-big trough {{ min-height: 20px; border-radius: 99px; }}
progressbar.pc-bar-big progress {{ min-height: 20px; border-radius: 99px; background-image: linear-gradient(90deg, {c}, {g}); }}
progressbar.pc-compute progress {{ background-color: {c}; background-image: none; }}
progressbar.pc-graphics progress {{ background-color: {g}; background-image: none; }}
progressbar.pc-pipelines progress {{ background-color: {p}; background-image: none; }}
.pc-dot-compute {{ color: {c}; }}
.pc-dot-graphics {{ color: {g}; }}
.pc-dot-pipelines {{ color: {p}; }}
.pc-ms-done {{ color: {g}; font-weight: 600; }}
.pc-ms-next {{ opacity: 0.8; }}
"""


def label(text="", css=None, xalign=0.0, ellipsize=True, wrap=False, markup=False):
    lab = Gtk.Label()
    if css and ("pc-kicker" in css or "pc-section" in css):
        ellipsize = False
    if markup:
        lab.set_markup(text)
    else:
        lab.set_text(text)
    lab.set_xalign(xalign)
    if ellipsize and not wrap:
        lab.set_ellipsize(Pango.EllipsizeMode.END)
    if wrap:
        lab.set_wrap(True)
        lab.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
    if css:
        for c in css.split():
            lab.add_css_class(c)
    return lab


def vbox(spacing=0):
    return Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=spacing)


def hbox(spacing=0):
    return Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=spacing)


def card(spacing=10):
    box = vbox(spacing)
    box.add_css_class("pc-card")
    return box


class Smooth:
    def __init__(self, apply, value=0.0, speed=0.14):
        self.apply = apply
        self.value = value
        self.target = value
        self.speed = speed
        self.shown = None

    def step(self):
        self.value += (self.target - self.value) * self.speed
        if abs(self.target - self.value) < 1e-4:
            self.value = self.target
        if self.shown != self.value:
            self.shown = self.value
            self.apply(self.value)


class CategoryRow(Gtk.Box):
    def __init__(self, cat_key, title):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        top = hbox(8)
        dot = label("●", f"pc-dot-{cat_key}")
        self.title = label(title, "pc-cat-title")
        self.count = label("", "pc-num", xalign=1.0)
        self.count.set_hexpand(True)
        top.append(dot)
        top.append(self.title)
        top.append(self.count)
        self.bar = Gtk.ProgressBar()
        self.bar.add_css_class("pc-bar")
        self.bar.add_css_class(f"pc-{cat_key}")
        self.info = label("", "pc-num pc-dim")
        self.append(top)
        self.append(self.bar)
        self.append(self.info)
        self.smooth = Smooth(self.bar.set_fraction)

    def update(self, cat):
        self.count.set_text(f"{fint(cat.done)} / {fint(cat.total)}")
        self.smooth.target = cat.fraction
        speed = f"{fint(cat.rate * 60)}/min" if cat.rate else "speed being measured"
        if cat.eta == 0:
            eta = "done"
        elif cat.eta is None:
            eta = "ETA being measured"
        else:
            eta = f"≈ {fdur_short(cat.eta)} left"
        queued = f"{fint(cat.queued)} queued" if cat.key != "pipelines" else f"{fint(max(0, cat.total - cat.done))} to build"
        self.info.set_text(f"{queued}  ·  {speed}  ·  {eta}")


class ChartArea(Gtk.DrawingArea):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.set_content_height(150)
        self.set_hexpand(True)
        self.data = []
        self.set_draw_func(self.draw)

    def text(self, cr, s, x, y, anchor="l", color=(1, 1, 1, 0.6), size=10, bold=False):
        layout = self.create_pango_layout(s)
        fd = Pango.FontDescription.from_string(f"Sans {'Bold ' if bold else ''}{size}")
        layout.set_font_description(fd)
        w, h = layout.get_pixel_size()
        if anchor == "r":
            x -= w
        elif anchor == "c":
            x -= w / 2
        cr.set_source_rgba(*color)
        cr.move_to(x, y - h / 2)
        PangoCairo.show_layout(cr, layout)
        return w

    def draw(self, area, cr, w, h):
        pal = self.win.pal
        fg = self.get_color()
        dim = (fg.red, fg.green, fg.blue, 0.6)
        left, right, top, bottom = 46, 14, 26, 24
        pw, ph = w - left - right, h - top - bottom
        data = self.data
        if len(data) < 2:
            self.text(cr, "Measuring speed…", w / 2, h / 2, "c", dim, 12)
            return
        peak = max(max(d[1] + d[2], d[3]) for d in data)
        nice = [10, 20, 30, 50, 80, 100, 150, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 5000, 10000]
        ymax = next((n for n in nice if n >= peak * 1.12), peak * 1.12)
        span = CHART_SPAN
        tmin = -min(span, -data[0][0]) if data else -span
        tmin = -span if -data[0][0] > span * 0.98 else data[0][0]

        def X(t):
            return left + (t - tmin) / (0 - tmin) * pw if tmin < 0 else left

        def Y(v):
            return top + ph - v / ymax * ph

        cr.set_line_width(1)
        for i in range(5):
            v = ymax * i / 4
            y = round(Y(v)) + 0.5
            cr.set_source_rgba(*pal["grid"])
            cr.move_to(left, y)
            cr.line_to(left + pw, y)
            cr.stroke()
            self.text(cr, fint(v), left - 8, y, "r", dim, 9)
        for mins in range(0, 31, 10):
            t = -mins * 60
            if t < tmin:
                continue
            x = round(X(t)) + 0.5
            self.text(cr, "now" if mins == 0 else f"−{mins} min", x, h - 10, "r" if mins == 0 else "c", dim, 9)
        pts = [(X(d[0]), d) for d in data]
        cr.save()
        cr.rectangle(left, top - 4, pw, ph + 6)
        cr.clip()

        def area_path(lower, upper):
            cr.move_to(pts[0][0], Y(lower(pts[0][1])))
            for x, d in pts:
                cr.line_to(x, Y(upper(d)))
            for x, d in reversed(pts):
                cr.line_to(x, Y(lower(d)))
            cr.close_path()

        for key, lo, up in (("graphics", lambda d: d[1], lambda d: d[1] + d[2]),):
            col = pal[key]
            area_path(lo, up)
            cr.set_source_rgba(col[0], col[1], col[2], 0.42)
            cr.fill_preserve()
            cr.set_source_rgba(col[0], col[1], col[2], 0.0)
            cr.new_path()
            cr.set_line_width(1.6)
            cr.set_source_rgba(col[0], col[1], col[2], 0.95)
            first = True
            for x, d in pts:
                if first:
                    cr.move_to(x, Y(up(d)))
                    first = False
                else:
                    cr.line_to(x, Y(up(d)))
            cr.stroke()
        col = pal["pipelines"]
        cr.set_source_rgba(*col, 1.0)
        cr.set_line_width(2)
        cr.set_dash([5, 3])
        first = True
        for x, d in pts:
            if first:
                cr.move_to(x, Y(d[3]))
                first = False
            else:
                cr.line_to(x, Y(d[3]))
        cr.stroke()
        cr.set_dash([])
        cr.restore()
        lx = left + 8
        for key, name in (("graphics", "modules"), ("pipelines", "pipelines")):
            col = pal[key]
            cr.set_source_rgba(*col, 1.0)
            cr.rectangle(lx, 8, 10, 10)
            cr.fill()
            lx += 16 + self.text(cr, name, lx + 16, 13, "l", dim, 10)
            lx += 12


class MemGauge(Gtk.DrawingArea):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.set_content_height(30)
        self.set_hexpand(True)
        self.state = None
        self.set_draw_func(self.draw)

    def draw(self, area, cr, w, h):
        pal = self.win.pal
        fg = self.get_color()
        st = self.state
        bh = 18
        y = (h - bh) / 2
        r = bh / 2

        def pill(x0, x1):
            cr.new_sub_path()
            cr.arc(x0 + r, y + r, r, math.pi / 2, 3 * math.pi / 2)
            cr.arc(x1 - r, y + r, r, -math.pi / 2, math.pi / 2)
            cr.close_path()

        pill(0, w)
        cr.set_source_rgba(*pal["soft"])
        cr.fill()
        if not st:
            return
        total, avail, rss = st
        used_other = max(0.0, total - avail - rss)
        cr.save()
        pill(0, w)
        cr.clip()
        x = 0.0
        cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.28)
        cr.rectangle(x, y, used_other / total * w, bh)
        cr.fill()
        x += used_other / total * w
        col = pal["compute"]
        cr.set_source_rgba(*col, 0.95)
        cr.rectangle(x, y, rss / total * w, bh)
        cr.fill()
        x += rss / total * w
        gib = avail / 2 ** 30
        col = pal["warn"] if gib < PAUSE_BELOW_GIB else pal["mid"] if gib < RESUME_ABOVE_GIB else pal["ok"]
        cr.set_source_rgba(*col, 0.9)
        cr.rectangle(x, y, w - x, bh)
        cr.fill()
        cr.restore()
        tx = (total - PAUSE_BELOW_GIB * 2 ** 30) / total * w
        cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.95)
        cr.set_line_width(2)
        cr.move_to(round(tx), y - 4)
        cr.line_to(round(tx), y + bh + 4)
        cr.stroke()


class CpuGauge(Gtk.DrawingArea):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.set_content_height(30)
        self.set_hexpand(True)
        self.state = None
        self.set_draw_func(self.draw)

    def draw(self, area, cr, w, h):
        pal = self.win.pal
        fg = self.get_color()
        bh = 18
        y = (h - bh) / 2
        r = bh / 2

        def pill(x0, x1):
            cr.new_sub_path()
            cr.arc(x0 + r, y + r, r, math.pi / 2, 3 * math.pi / 2)
            cr.arc(x1 - r, y + r, r, -math.pi / 2, math.pi / 2)
            cr.close_path()

        pill(0, w)
        cr.set_source_rgba(*pal["soft"])
        cr.fill()
        if not self.state:
            return
        cores, system_busy, precook = self.state
        cr.save()
        pill(0, w)
        cr.clip()
        other = max(0.0, system_busy - precook)
        cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.28)
        cr.rectangle(0, y, min(cores, system_busy) / cores * w, bh)
        cr.fill()
        col = pal["compute"]
        cr.set_source_rgba(*col, 0.95)
        cr.rectangle(0, y, min(cores, precook) / cores * w, bh)
        cr.fill()
        cr.restore()


class PrecookWindow(Adw.ApplicationWindow):
    def __init__(self, app, args, source, pid):
        super().__init__(application=app, title="Shader preparation")
        self.args = args
        self.source = source
        self.pid = pid
        self.work = args.demo or args.work
        self.pal = palette(Adw.StyleManager.get_default().get_dark())
        self.passes = {"small": Pass(), "big": Pass()}
        self.pause_log = PauseLog(os.path.join(self.work, "pauses.log"))
        self.achieved = {}
        self.first_metrics = True
        self.milestone_order = []
        self.sys_pid = None
        self.sys_pid_checked = 0.0
        self.prev_cpu = None
        self.prev_sys_cpu = None
        self.thread_hist = collections.deque(maxlen=8)
        self.rss_now = None
        self.cpu_precook = None
        self.cpu_system = None
        self.final = None
        self.close_at = None
        self.done_notified = False
        self.max_pct = 0.0
        self.started = time.monotonic()
        self.last_update_wall = time.time()
        self.item_rate = 0.0
        self.counter_target = 0.0
        self.counter_shown = 0.0
        self.pid_gone_at = None
        self.small_end_t = 0.0
        self.stamp = os.path.basename(os.path.normpath(self.work))
        self.metrics = None
        self.set_default_size(1040, -1)
        self.build_ui()
        self.apply_css()
        Adw.StyleManager.get_default().connect("notify::dark", lambda *a: self.on_theme())
        self.update()
        GLib.timeout_add(1000, self.on_second)
        GLib.timeout_add(40, self.on_frame)
        if args.screenshot:
            GLib.timeout_add_seconds(int(args.screenshot_after), self.take_screenshot)

    def on_theme(self):
        self.pal = palette(Adw.StyleManager.get_default().get_dark())
        self.apply_css()
        self.chart.queue_draw()
        self.mem_gauge.queue_draw()
        self.cpu_gauge.queue_draw()

    def apply_css(self):
        if not hasattr(self, "provider"):
            self.provider = Gtk.CssProvider()
            Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), self.provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.provider.load_from_string(css_for(Adw.StyleManager.get_default().get_dark()))

    def build_ui(self):
        self.toasts = Adw.ToastOverlay()
        view = Adw.ToolbarView()
        header = Adw.HeaderBar()
        self.window_title = Adw.WindowTitle(title="Shader preparation", subtitle=self.stamp)
        header.set_title_widget(self.window_title)
        view.add_top_bar(header)
        page = vbox(10)
        page.set_margin_top(12)
        page.set_margin_bottom(14)
        page.set_margin_start(14)
        page.set_margin_end(14)
        view.set_content(page)
        self.toasts.set_child(view)
        self.set_content(self.toasts)

        head = card(6)
        row = hbox(10)
        self.live_dot = label("●", "pc-good")
        self.title_label = label("Shader precook", "title-4")
        self.title_label.set_hexpand(True)
        self.alert_chip = label("", "pc-chip-bad")
        self.alert_chip.set_visible(False)
        self.step_chip = label("Starting…", "pc-chip")
        row.append(self.live_dot)
        row.append(self.title_label)
        if self.source.demo:
            row.append(label("DEMO", "pc-chip-demo"))
        row.append(self.alert_chip)
        row.append(self.step_chip)
        head.append(row)
        mid = hbox(24)
        pct_box = vbox(0)
        pct_box.append(label("PROGRESS", "pc-kicker"))
        self.pct_label = label("0%", "pc-big-pct")
        pct_box.append(self.pct_label)
        mid.append(pct_box)
        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        mid.append(spacer)
        self.eta_label = label("measuring…", "pc-eta")
        self.end_label = label("—", "pc-eta")
        self.elapsed_label = label("0 s", "pc-eta")
        for title, widget in (("TIME LEFT", self.eta_label), ("ENDS AT", self.end_label), ("ELAPSED", self.elapsed_label)):
            b = vbox(0)
            b.set_valign(Gtk.Align.END)
            b.set_margin_start(10)
            b.append(label(title, "pc-kicker"))
            b.append(widget)
            mid.append(b)
        head.append(mid)
        self.main_bar = Gtk.ProgressBar()
        self.main_bar.add_css_class("pc-bar-big")
        self.main_smooth = Smooth(self.main_bar.set_fraction)
        head.append(self.main_bar)
        foot = hbox(10)
        self.counter_label = label("0", "pc-counter")
        foot.append(self.counter_label)
        self.counter_caption = label("items processed", "pc-dim")
        self.counter_caption.set_valign(Gtk.Align.END)
        self.counter_caption.set_margin_bottom(3)
        foot.append(self.counter_caption)
        sp = Gtk.Box()
        sp.set_hexpand(True)
        foot.append(sp)
        self.status_line = label("", "pc-num pc-dim", xalign=1.0)
        self.status_line.set_valign(Gtk.Align.END)
        self.status_line.set_margin_bottom(3)
        foot.append(self.status_line)
        head.append(foot)
        page.append(head)

        row2 = hbox(10)
        row2.set_homogeneous(True)
        cats = card(10)
        cats.append(label("BY CATEGORY", "pc-section"))
        self.cat_rows = {}
        for key, title in (("graphics", "Shader modules"), ("pipelines", "Pipelines")):
            r = CategoryRow(key, title)
            self.cat_rows[key] = r
            cats.append(r)
        chart_card = card(6)
        chart_head = hbox(8)
        chart_head.append(label("SPEED · 30 MIN", "pc-section"))
        self.chart_now = label("", "pc-num", xalign=1.0)
        self.chart_now.set_hexpand(True)
        chart_head.append(self.chart_now)
        chart_card.append(chart_head)
        self.chart = ChartArea(self)
        chart_card.append(self.chart)
        row2.append(cats)
        row2.append(chart_card)
        page.append(row2)

        row3 = hbox(10)
        row3.set_homogeneous(True)
        live = card(6)
        live.append(label("LIVE", "pc-section"))
        run = hbox(10)
        self.running_label = label("—", "pc-tile-num")
        run.append(self.running_label)
        run_text = vbox(0)
        run_text.set_valign(Gtk.Align.CENTER)
        run_text.append(label("compiling now", "pc-event"))
        self.running_sub = label("", "pc-num pc-dim")
        run_text.append(self.running_sub)
        run.append(run_text)
        live.append(run)
        self.mem_gauge = MemGauge(self)
        live.append(self.mem_gauge)
        self.mem_l1 = label("", "pc-num")
        live.append(self.mem_l1)
        self.cpu_gauge = CpuGauge(self)
        live.append(self.cpu_gauge)
        self.cpu_l1 = label("", "pc-num")
        live.append(self.cpu_l1)
        self.pause_line = label("", "pc-num")
        live.append(self.pause_line)
        ev = card(6)
        ev.append(label("LATEST BATCHES FINISHED", "pc-section"))
        self.event_rows = []
        for _ in range(5):
            l = label("", "pc-event")
            self.event_rows.append(l)
            ev.append(l)
        ms = card(6)
        ms.append(label("MILESTONES", "pc-section"))
        self.ms_rows = []
        for _ in range(5):
            l = label("", "pc-event")
            self.ms_rows.append(l)
            ms.append(l)
        row3.append(live)
        row3.append(ev)
        row3.append(ms)
        page.append(row3)

    def take_screenshot(self):
        path = self.args.screenshot
        try:
            w, h = self.get_width(), self.get_height()
            paintable = Gtk.WidgetPaintable.new(self.get_content())
            snap = Gtk.Snapshot()
            bg = Gdk.RGBA()
            bg.parse("#242424" if Adw.StyleManager.get_default().get_dark() else "#fafafb")
            snap.append_color(bg, Graphene.Rect().init(0, 0, w, h))
            paintable.snapshot(snap, w, h)
            node = snap.to_node()
            texture = self.get_native().get_renderer().render_texture(node, Graphene.Rect().init(0, 0, w, h))
            texture.save_to_png(path)
            print(f"capture : {path}", flush=True)
        except Exception as exc:
            print(f"capture impossible : {exc}", file=sys.stderr, flush=True)
        if self.args.screenshot_exit:
            self.close()
        return False

    def current_step(self):
        if self.passes["big"].seen:
            return "big"
        return "small"

    def on_second(self):
        self.update()
        return True

    def read_system(self):
        now = time.monotonic()
        if self.source.demo:
            self.sys_pid = None
        elif self.sys_pid is None or not pid_alive(self.sys_pid):
            if now - self.sys_pid_checked > 3:
                self.sys_pid_checked = now
                self.sys_pid = find_precache_pid(self.work)
                self.prev_cpu = None
        self.rss_now = None
        self.cpu_precook = None
        threads_active = None
        threads_total = None
        state = None
        if self.sys_pid:
            try:
                with open(f"/proc/{self.sys_pid}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            self.rss_now = int(line.split()[1]) * 1024
                            break
            except OSError:
                pass
            fields = proc_stat(self.sys_pid)
            if fields:
                state = fields[0]
                ticks = int(fields[11]) + int(fields[12])
                hz = os.sysconf("SC_CLK_TCK")
                if self.prev_cpu and now > self.prev_cpu[0]:
                    self.cpu_precook = max(0.0, (ticks - self.prev_cpu[1]) / hz / (now - self.prev_cpu[0]))
                self.prev_cpu = (now, ticks)
            active = total = 0
            try:
                for tid in os.listdir(f"/proc/{self.sys_pid}/task"):
                    try:
                        with open(f"/proc/{self.sys_pid}/task/{tid}/comm") as f:
                            name = f.read().strip()
                        if name != "kytyPipelineMan":
                            continue
                        st = proc_stat_task(self.sys_pid, tid)
                        total += 1
                        if st in ("R", "D"):
                            active += 1
                    except OSError:
                        continue
            except OSError:
                pass
            if total:
                self.thread_hist.append(active)
                threads_active = sum(self.thread_hist) / len(self.thread_hist)
                threads_total = total
        self.proc_state = state
        self.threads = (threads_active, threads_total)
        try:
            with open("/proc/stat") as f:
                parts = f.readline().split()[1:]
            vals = [int(x) for x in parts]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals[:8])
            if self.prev_sys_cpu:
                dt = total - self.prev_sys_cpu[0]
                di = idle - self.prev_sys_cpu[1]
                if dt > 0:
                    self.cpu_system = max(0.0, min(1.0, 1 - di / dt))
            self.prev_sys_cpu = (total, idle)
        except (OSError, ValueError):
            pass
        return meminfo()

    def update(self):
        for part, line in self.source.poll():
            self.passes[part].feed(line)
        mem = self.read_system()
        step = self.current_step()
        if step == "big" and self.passes["small"].samples:
            self.small_end_t = self.passes["small"].samples[-1][0]
        m = compute_metrics(self.passes, step, self.passes["small"].done)
        self.metrics = m
        now = time.time()
        if m:
            self.max_pct = max(self.max_pct, m.pct)
            m.pct_global = self.max_pct
        self.update_header(m, now)
        self.update_categories(m)
        self.update_live(m, mem)
        self.update_events(step)
        self.update_milestones(m)
        self.check_finish()
        self.update_status_line()

    def update_header(self, m, now):
        step = self.current_step()
        if not m:
            self.step_chip.set_text("Starting…")
            self.pct_label.set_text("0 %")
            self.eta_label.set_text("measuring…")
            self.end_label.set_text("—")
            self.elapsed_label.set_text(fdur(time.monotonic() - self.started))
            self.main_smooth.target = 0.0
            return
        self.step_chip.set_text(STEP_TITLES[step])
        self.title_label.set_text("Shader precook")
        self.pct_label.set_text(f"{int(self.max_pct * 100)}%")
        self.main_smooth.target = self.max_pct
        scale = self.source.speed
        if self.final:
            self.eta_label.set_text("done" if self.final == "ok" else "—")
            self.end_label.set_text(datetime.datetime.now().strftime("%H:%M"))
        elif m.eta is None:
            self.eta_label.set_text("measuring…")
            self.end_label.set_text("—")
        else:
            self.eta_label.set_text(fdur_short(m.eta / scale) if scale == 1 else fdur_short(m.eta))
            self.end_label.set_text(fclock(now + m.eta / scale))
        elapsed = self.small_end_t + m.t if step == "big" else m.t
        self.elapsed_label.set_text(fdur(elapsed))
        self.window_title.set_subtitle(f"{self.stamp}  ·  {fint(m.finished)} of {fint(m.total)}")
        rate_items = m.rate_items or 0.0
        self.item_rate = rate_items
        self.counter_base = float(m.finished)
        self.counter_stamp = time.monotonic()
        self.counter_target = self.counter_base
        if self.counter_shown == 0 or getattr(self, "counter_step", step) != step:
            self.counter_shown = max(0.0, self.counter_base - 40)
        self.counter_step = step
        self.counter_caption.set_text(f"items processed  ·  {fint(rate_items * 60)}/min" if rate_items else "items processed")

    def update_categories(self, m):
        if not m:
            return
        for cat in m.cats:
            self.cat_rows[cat.key].update(cat)

    def update_live(self, m, mem):
        running = m.running if m else None
        threads_active, threads_total = self.threads
        self.running_label.set_text("—" if running is None else str(running))
        if threads_total:
            self.running_sub.set_text(f"{fdec(threads_active)} of {threads_total} threads busy")
        else:
            self.running_sub.set_text("from the log" if running is not None else "")
        total = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", 0)
        rss = self.rss_now or 0
        if total:
            self.mem_gauge.state = (total, avail, rss)
            self.mem_gauge.queue_draw()
            gib = avail / 2 ** 30
            self.mem_l1.remove_css_class("pc-bad")
            if gib < PAUSE_BELOW_GIB:
                self.mem_l1.add_css_class("pc-bad")
            pre = f"kyty {fdec(rss / 2 ** 30)} GiB" if self.rss_now else "kyty n/a"
            self.mem_l1.set_text(f"RAM {fdec(gib)} GiB free · {pre}")
            self.mem_gauge.set_tooltip_text("Grey: other programs · blue: kyty · colour: available.")
        cores = os.cpu_count() or 1
        if self.cpu_system is not None:
            busy = self.cpu_system * cores
            pre = self.cpu_precook if self.cpu_precook is not None else 0.0
            self.cpu_gauge.state = (cores, busy, pre)
            self.cpu_gauge.queue_draw()
            mine = f"kyty {fdec(self.cpu_precook)} cores" if self.cpu_precook is not None else "kyty n/a"
            self.cpu_l1.set_text(f"CPU {int(round(self.cpu_system * 100))}% of {cores} threads · {mine}")
        step = self.current_step()
        if self.passes[step].samples:
            self.chart.data = series_rates(self.passes[step].samples)
            if self.chart.data:
                last = self.chart.data[-1]
                self.chart_now.set_text(f"{fint(last[1] + last[2])} modules/min · {fint(last[3])} pipelines/min")
            self.chart.queue_draw()
        ps = self.pause_log.summary(step)
        suspended = ps["suspended_at"] is not None and (self.sys_pid is None or getattr(self, "proc_state", None) in ("T", "t", None))
        if self.source.demo and self.args.demo_pause and self.metrics:
            if 0.5 <= self.metrics.pct_global < 0.7:
                suspended = True
                ps = dict(ps, reason="available memory 11 GiB", count=ps["count"] + 1)
        self.pause_line.remove_css_class("pc-bad")
        self.pause_line.remove_css_class("pc-good")
        if suspended:
            self.set_alert("Paused: low memory" if "memory" in ps["reason"] else "Paused", "bad")
            self.pause_line.set_text(f"PAUSED — {ps['reason']}. Resumes by itself.")
            self.pause_line.add_css_class("pc-bad")
        else:
            if not self.final:
                self.set_alert(None, None)
            if ps["count"]:
                tail = f", resumed at {ps['last']}" if ps["resume"] else ""
                self.pause_line.set_text(f"{ps['count']} pause{'s' if ps['count'] > 1 else ''} this pass ({fdur(ps['total'])}{tail})")
            else:
                self.pause_line.add_css_class("pc-good")
                self.pause_line.set_text("✓ No memory pause this pass")

    def update_events(self, step):
        events = list(self.passes[step].events)[-len(self.event_rows):][::-1]
        for i, row in enumerate(self.event_rows):
            if i < len(events):
                t, kind, text = events[i]
                icon = {"batch": "▸", "end": "✔", "disk": "◆"}.get(kind, "▸")
                row.set_text(f"{icon} {int(t) // 60:02d}:{int(t) % 60:02d}  {text}")
                row.set_opacity(max(0.5, 1.0 - 0.12 * i))
            else:
                row.set_text("")

    def update_milestones(self, m):
        if not m:
            return
        defs = milestone_defs(m)
        newly = []
        for key, text, ok, hint in defs:
            if ok and key not in self.achieved:
                self.achieved[key] = (text, time.time(), self.first_metrics)
                if not self.first_metrics:
                    newly.append(text)
                self.milestone_order.append(key)
        self.first_metrics = False
        for text in newly[:2]:
            self.toasts.add_toast(Adw.Toast.new(f"🎯 {text}"))
        pending = [(text, hint) for key, text, ok, hint in defs if not ok and key not in self.achieved]
        lines = []
        for key in reversed(self.milestone_order[-4:]):
            text, when, early = self.achieved[key]
            suffix = "" if early else f"  ({datetime.datetime.fromtimestamp(when).strftime('%H:%M')})"
            lines.append(("pc-ms-done", f"✓  {text}{suffix}"))
        for text, hint in pending[:8 - len(lines)]:
            lines.append(("pc-ms-next", f"○  {text}" + (f"  ·  {hint}" if hint else "")))
        for i, row in enumerate(self.ms_rows):
            for c in ("pc-ms-done", "pc-ms-next"):
                row.remove_css_class(c)
            if i < len(lines):
                row.add_css_class(lines[i][0])
                row.set_text(lines[i][1])
            else:
                row.set_text("")

    def check_finish(self):
        step = self.current_step()
        big_done = self.passes["big"].done
        if self.source.demo:
            if self.source.finished() and big_done and not self.final:
                self.set_final("ok")
            return
        alive = pid_alive(self.pid)
        if big_done and self.passes["big"].interrupted and not self.final:
            self.set_final("stopped")
            return
        if big_done and not self.final and (self.passes["big"].summary or True):
            status = read_status(self.args.status)
            if status == "":
                if not alive or not self.args.status:
                    self.set_final("ok" if big_done else "stopped")
            elif status == "0":
                self.set_final("ok")
            else:
                self.set_final("failed")
        if not alive and not self.final:
            if self.pid_gone_at is None:
                self.pid_gone_at = time.monotonic()
            status = read_status(self.args.status)
            if status == "0":
                self.set_final("ok")
            elif status:
                self.set_final("failed")
            elif not self.args.status or time.monotonic() - self.pid_gone_at > CLOSE_DELAY:
                self.set_final("ok" if big_done else "stopped")
        elif not alive and self.final == "ok" and self.close_at is not None:
            self.close_at = min(self.close_at, time.monotonic() + 3)

    def set_final(self, kind):
        if self.final:
            return
        self.final = kind
        if kind == "ok":
            self.max_pct = 1.0
            gone = self.pid is not None and not pid_alive(self.pid)
            self.close_at = time.monotonic() + (3 if gone else CLOSE_DELAY)
            self.set_alert("✓ Shaders ready", "ok")
            self.main_smooth.target = 1.0
            self.pct_label.set_text("100%")
            elapsed = self.small_end_t + (self.passes["big"].samples[-1][0] if self.passes["big"].samples else 0)
            self.notify("Shaders ready", f"Shader preparation finished in {fdur(elapsed)}. The game can start.")
            self.toasts.add_toast(Adw.Toast.new("🎉 Shader preparation finished"))
        elif kind == "failed":
            self.set_alert("✗ Preparation failed", "bad")
            self.notify("Shader preparation failed", "The game will stay closed. See the precook log.")
        else:
            self.set_alert("Stopped before the end", "bad")

    def set_alert(self, text, kind):
        for c in ("pc-chip-bad", "pc-chip-ok"):
            self.alert_chip.remove_css_class(c)
        if not text:
            self.alert_chip.set_visible(False)
            return
        self.alert_chip.add_css_class("pc-chip-ok" if kind == "ok" else "pc-chip-bad")
        self.alert_chip.set_text(text)
        self.alert_chip.set_visible(True)

    def notify(self, title, body):
        if self.done_notified:
            return
        self.done_notified = True
        try:
            subprocess.Popen(["notify-send", "-a", "Precook", "-i", "dialog-information", "-u", "normal", title, body],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
        n = Gio.Notification.new(title)
        n.set_body(body)
        n.set_priority(Gio.NotificationPriority.HIGH)
        self.get_application().send_notification("precook-finished", n)

    def update_status_line(self):
        if self.final == "ok" and self.close_at:
            left = max(0, int(math.ceil(self.close_at - time.monotonic())))
            self.status_line.set_text(f"Done · closing in {left} s")
        elif self.final == "failed":
            self.status_line.set_text("Failed · window left open")
        elif self.final == "stopped":
            self.status_line.set_text("Stopped")
        elif self.source.demo:
            self.status_line.set_text(f"Replay at ×{self.source.speed:g}")
        else:
            self.status_line.set_text("Read-only · closing this window does not stop the precook")

    def on_frame(self):
        self.main_smooth.step()
        for row in self.cat_rows.values():
            row.smooth.step()
        if hasattr(self, "counter_base"):
            scale = self.source.speed
            if self.final == "ok":
                target = self.counter_base
            else:
                elapsed = min(2.0, (time.monotonic() - self.counter_stamp) * scale)
                target = self.counter_base + self.item_rate * elapsed
            if target > self.counter_shown:
                self.counter_shown += (target - self.counter_shown) * 0.12
            self.counter_label.set_text(fint(self.counter_shown))
        phase = (math.sin(time.monotonic() * 3.2) + 1) / 2
        self.live_dot.set_opacity(0.35 + 0.65 * phase if not self.final else 1.0)
        if self.close_at is not None and time.monotonic() >= self.close_at:
            self.close_at = None
            self.close()
            return False
        return True


def proc_stat_task(pid, tid):
    try:
        with open(f"/proc/{pid}/task/{tid}/stat", "rb") as f:
            raw = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    return raw[raw.rfind(")") + 2:].split()[0]


class PrecookApp(Adw.Application):
    def __init__(self, args):
        super().__init__(application_id="fr.simnjs.PrecookWindow", flags=Gio.ApplicationFlags.NON_UNIQUE)
        self.args = args
        self.connect("activate", self.on_activate)

    def on_activate(self, app):
        args = self.args
        if args.demo:
            source = DemoSource(args.demo, args.speed)
            pid = None
        else:
            source = LiveSource(args.work, args.pid)
            pid = args.pid
        win = PrecookWindow(self, args, source, pid)
        win.present()


def main():
    parser = argparse.ArgumentParser(description="Precook progress window (GTK4 + libadwaita), read-only.")
    parser.add_argument("work", nargs="?", help="folder with the precompile.log of a kyty --precompile-shaders run")
    parser.add_argument("pid", nargs="?", type=int, help="tracked PID: the window closes when it disappears")
    parser.add_argument("status", nargs="?", help="status file (exit code of the precook)")
    parser.add_argument("--demo", metavar="DOSSIER", help="replay the precompile.log of a finished run")
    parser.add_argument("--speed", type=float, default=30.0, help="replay speed-up (default 30)")
    parser.add_argument("--demo-pause", action="store_true", help="simulate a memory pause during the replay")
    parser.add_argument("--screenshot", metavar="PNG", help="save a screenshot of the window")
    parser.add_argument("--screenshot-after", type=float, default=8.0)
    parser.add_argument("--screenshot-exit", action="store_true")
    args = parser.parse_args()
    if not args.demo and (not args.work or args.pid is None):
        parser.error("usage: precook-window.py <log folder> <tracked pid> [status file]  or  --demo <folder>")
    app = PrecookApp(args)
    return app.run([sys.argv[0]])


if __name__ == "__main__":
    sys.exit(main())
