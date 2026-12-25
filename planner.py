#!/usr/bin/env python3
"""Plan how to share one pi run between several computers.

On each computer run

    ./main --bench

and bring its result to one computer: either the file it saves,
output/bench-HOSTNAME.txt, or the last line it prints, the one that starts
with BENCH. Then:

    python3 planner.py 1G bench-laptop.txt bench-server.txt
    python3 planner.py 1G "BENCH v=3 digits=..." "BENCH v=3 digits=..."

(or run `python3 planner.py` with no arguments and answer the questions).
The computers are called Device 1, Device 2, ... in the order given; write
NAME=file or NAME="BENCH ..." to name one yourself. It prints the --part
command for each device, which one should do the --merge and on which mix,
and what the run should cost in time and memory. The merge goes to the device
with the most free memory unless --merge-on says otherwise (a number, or a
name): --merge-on 1.

What the plan is built from
---------------------------
Everything that differs between machines is taken from that machine's BENCH
line, not assumed:

  tN, mN      time and peak memory of a whole run on mix N at the benchmark size
  half        time of a whole run at half that size -> how time grows with size
  pa, pb      time of the first and second half as parts -> what a part costs
              next to a whole run of the same size
  pam, pbm    their peak memory -> how much more a part needs when it carries P
  gN, gNm     time and peak memory of the merge on mix N

Clock speed, memory bandwidth and AVX are printed for information only: the
timings above already contain their effect, and a model built on them would
predict worse than the measurement does. Where a line lacks a field (an older
program, or a failed step) the built-in figure below is used instead.

The plan is still an estimate: it stretches a one-minute benchmark to a run
hundreds of times longer. After a real run, --merge prints how long each part
took and the split that would have balanced them; use that next time.
"""

import argparse
import itertools
import math
import os
import re
import sys

GIB = 1024.0 ** 3

# ---- built-in figures --------------------------------------------------------
# Used only where a BENCH line has nothing measured. Keep in step with
# chudnovsky.cpp. All measured on an i5-13500H (16 threads, WSL2), 2026-12-06.

# MIXES: name, peak bytes per digit of a whole run on 1 / 2 / 4 / 8 / 16 threads.
MIXES = [
    ("FLINT",                                          [15.5, 21.0, 27.5, 31.0, 35.0]),
    ("FLINT, root merge one product at a time",        [14.0, 15.5, 19.0, 22.0, 25.0]),
    ("FLINT, root on GMP, top 3 merges one at a time", [10.0, 11.5, 13.5, 14.5, 16.5]),
    ("GMP",                                            [10.0, 14.0, 17.5, 19.0, 20.0]),
]
MIX_GMP = 3
# A machine's own measurement never lowers these: peaks depend on how the
# tasks happen to overlap, and one run can read low. Mix 1 at 200M digits
# peaked at 3504, 3506 and 4647 MiB on three runs of the same command.
BASE_BYTES = 64 * 1024 * 1024
MEASURED_MARGIN = 1.10  # measured memory is rounded up by this much

# Time of a whole run on each mix relative to mix 0 (100M digits: 15.3, 16.4,
# 21.5, 28.7 s).
MIX_TIME = [1.00, 1.07, 1.40, 1.88]

# Time grows faster than the digit count: time ~ digits^e. On a quiet machine
# mix 0 took 3.06, 6.30 and 14.4 s at 25M, 50M and 100M, and mix 1 6.74, 15.4
# and 33.0 s at 50M, 100M and 200M: e is 1.04, 1.19, 1.20 and 1.10 from one
# doubling to the next, so a single 25M->50M step is a noisy reading. The
# machine's own figure is therefore averaged with this one and kept inside
# the limits.
TIME_EXPONENT = 1.17
EXPONENT_LIMITS = (1.10, 1.30)

# A part costs about what a whole run of its own size costs: it skips the final
# step but its terms are larger, and the two roughly cancel. Measured on a
# quiet machine, half-parts / whole run at half the size, mix 0 or 1: 0.98 and
# 0.91 at 50M, 0.97 and 0.94 at 100M, 0.83 and 0.89 at 200M. Time is NOT
# proportional to the share: at 100M a 25% part took 2.6-2.8 s, 50% 5.9-6.1 s,
# 75% 9.4 s. On GMP the final step is a bigger slice of a whole run, so a GMP
# part is cheaper next to one: 8.8 s against 11.5 s (0.77) -- applied as
# PART_TIME_GMP when the machine's part cost was measured on a FLINT mix.
PART_TIME = 0.95
PART_TIME_GMP = 0.80

# Peak memory of a part / peak of a whole run of its size, same mix. A part
# that carries P (every part but the last) runs four products at its root
# instead of three; on mix 0 they run at once: 1956 MiB against 1414 MiB for a
# 50% part of 100M. Mixes that take the root one product at a time barely
# notice (mix 1: 928 against 929 MiB; mix 2: 591 against 721; mix 3: 916
# against 847). The benchmark's own reading never lowers these: at 50M the
# same ratio for mix 0 read 1.05, because parts that small do not run their
# root products in parallel yet.
PART_MEM_WITH_P = [1.40, 1.05, 1.05, 1.15]
PART_MEM_LAST = 1.10

# The merge step (join the parts, square root, Q*S, division), by the mix it
# runs on. Time is relative to a whole run on mix 0 (100M, quiet machine: 5.1,
# 9.4 and 13.4 s on mixes 0, 2, 3 against 14.4 s); memory is bytes per digit,
# close to linear in digits and a little higher per digit at small sizes (50M:
# 1086, 786, 661 MiB; 100M: 1897, 1285, 1005 MiB; 200M: 3997 MiB on mix 1), so
# a benchmark's figure is used as it is, without a further margin. A machine
# without FLINT: 13.9 s against its 28.7 s whole run.
MERGE_TIME = [0.36, 0.36, 0.65, 0.93]
MERGE_TIME_GMP_ONLY = 0.48
MERGE_BYTES = [20.5, 20.5, 13.5, 10.7]

RAM_MARGIN = 0.90       # plan to use at most this much of the free RAM
PART_FILE_BYTES = (1.30, 1.05)   # per digit of the share: with P, and the last part


def table_bytes_per_digit(mix, threads):
    row = MIXES[mix][1]
    l = min(4.0, math.log2(threads)) if threads > 1 else 0.0
    i = min(3, int(l))
    return row[i] + (row[i + 1] - row[i]) * (l - i)


# ---- input -------------------------------------------------------------------

def parse_digits(text):
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([kKmMgG]?)\s*", text)
    if not m:
        raise ValueError("not a digit count: %r" % text)
    scale = {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()]
    n = int(round(float(m.group(1)) * scale))
    if n < 1:
        raise ValueError("not a digit count: %r" % text)
    return n


def bench_line(text):
    """A BENCH line, given either the line itself or the name of a file that
    holds one (looked for as written, then in output/)."""
    if "BENCH" in text:
        return text
    for path in (text, os.path.join("output", text)):
        if os.path.isfile(path):
            with open(path, "r", errors="replace") as f:
                lines = [l.strip() for l in f if l.lstrip().startswith("BENCH")]
            if not lines:
                raise ValueError("%s: no BENCH line in that file" % path)
            return lines[-1]
    raise ValueError("%r is neither a BENCH line nor a file that exists" % text)


class Machine:
    def __init__(self, name, line):
        line = bench_line(line.strip())
        f = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line)}
        if "BENCH" not in line or any(k not in f for k in ("digits", "threads", "ram_gib")):
            raise ValueError("%s: that is not a BENCH line from ./main --bench" % name)
        self.name = name
        self.bench_digits = f["digits"]
        self.threads = max(1, int(f["threads"]))
        self.ram = f["ram_gib"] * GIB
        self.flint = int(f.get("flint", 1)) == 1
        # whole runs: per-mix time (s) and peak memory (GiB) at bench_digits
        self.t = {m: f["t%d" % m] for m in range(4) if f.get("t%d" % m, 0) > 0}
        self.m = {m: f["m%d" % m] for m in range(4) if f.get("m%d" % m, 0) > 0}
        if not self.t and f.get("seconds", 0) > 0:          # first-version line: one time, one mix
            self.t = {int(f.get("mix", 0 if self.flint else MIX_GMP)): f["seconds"]}
        if not self.t or self.bench_digits < 1 or self.ram <= 0:
            raise ValueError("%s: the BENCH line has no usable timing" % name)
        self.ref = min(self.t)        # the mix the half-size run and the split were made on

        # growth of time with size
        self.exponent = TIME_EXPONENT
        half = f.get("half", 0)
        if half > 0:
            measured = math.log2(self.t[self.ref] / half)
            self.exponent = min(EXPONENT_LIMITS[1], max(EXPONENT_LIMITS[0], 0.5 * (measured + TIME_EXPONENT)))

        # a part next to a whole run of its own size (the half-size run), same mix
        self.part_time = {True: PART_TIME, False: PART_TIME}        # keyed by "carries P"
        self.part_mem = {}                                          # (mix, carries P) -> factor
        halfm = f.get("halfm", 0)
        for with_p, tk, mk in ((True, "pa", "pam"), (False, "pb", "pbm")):
            if half > 0 and f.get(tk, 0) > 0:
                self.part_time[with_p] = min(2.0, max(0.7, f[tk] / half))
            if halfm > 0 and f.get(mk, 0) > 0:
                room = halfm * GIB - BASE_BYTES
                if room > 0:
                    self.part_mem[(self.ref, with_p)] = min(2.5, max(1.0, (f[mk] * GIB - BASE_BYTES) / room))

        # the merge, per mix: time relative to a whole run on self.ref, bytes per digit
        self.merge_time, self.merge_bytes = {}, {}
        for m in range(4):
            if f.get("g%d" % m, 0) > 0:
                self.merge_time[m] = f["g%d" % m] / self.t[self.ref]
            if f.get("g%dm" % m, 0) > 0:
                self.merge_bytes[m] = max(0.0, f["g%dm" % m] * GIB - BASE_BYTES) / self.bench_digits
        self.info = f

    def mixes(self):
        return [0, 1, 2, 3] if self.flint else [MIX_GMP]

    # -- whole runs
    def whole_seconds(self, digits, mix):
        base = self.t.get(mix)
        if base is None:
            base = self.t[self.ref] * MIX_TIME[mix] / MIX_TIME[self.ref]
        return base * (digits / self.bench_digits) ** self.exponent

    def bytes_per_digit(self, mix):
        table = table_bytes_per_digit(mix, self.threads)
        if mix not in self.m:
            return table
        measured = max(0.0, self.m[mix] * GIB - BASE_BYTES) / self.bench_digits * MEASURED_MARGIN
        return max(measured, table)

    def peak_bytes(self, mix, digits):
        return BASE_BYTES + self.bytes_per_digit(mix) * digits

    # -- parts
    def part_cost(self, mix, with_p):
        """Time of a part next to a whole run of its own size on `mix`."""
        c = self.part_time[with_p]
        return c * PART_TIME_GMP if (mix == MIX_GMP and self.ref != MIX_GMP) else c

    def part_seconds(self, digits, share, mix, with_p):
        return self.part_cost(mix, with_p) * self.whole_seconds(digits * share, mix)

    def part_mem_factor(self, mix, with_p):
        default = PART_MEM_WITH_P[mix] if with_p else PART_MEM_LAST
        return max(default, self.part_mem.get((mix, with_p), default))

    def part_bytes(self, digits, share, mix, with_p):
        return BASE_BYTES + self.bytes_per_digit(mix) * digits * share * self.part_mem_factor(mix, with_p)

    def max_share(self, digits, mix, with_p):
        room = self.ram * RAM_MARGIN - BASE_BYTES
        return max(0.0, room / (self.bytes_per_digit(mix) * digits * self.part_mem_factor(mix, with_p)))

    def share_for_time(self, digits, seconds, mix, with_p):
        """Share of the series this machine gets through in `seconds`."""
        base = self.part_cost(mix, with_p) * self.whole_seconds(self.bench_digits, mix)
        return (seconds / base) ** (1.0 / self.exponent) * self.bench_digits / digits

    # -- the merge
    def merge_options(self, digits):
        """(seconds, bytes, mix) for each mix this machine can merge on, fastest first."""
        out = []
        for m in self.mixes():
            src = 0 if (m == 1 and 0 in self.merge_time) else m     # mixes 0 and 1 merge alike
            if src in self.merge_time:
                secs = self.merge_time[src] * self.whole_seconds(digits, self.ref)
            elif self.ref == MIX_GMP:
                secs = MERGE_TIME_GMP_ONLY * self.whole_seconds(digits, MIX_GMP)
            else:       # MERGE_TIME is relative to a mix-0 whole run
                secs = MERGE_TIME[m] * self.whole_seconds(digits, self.ref) / MIX_TIME[self.ref]
            per_digit = self.merge_bytes.get(src, MERGE_BYTES[m] * MEASURED_MARGIN)
            out.append((secs, BASE_BYTES + per_digit * digits, m))
        return sorted(out)

    def describe(self):
        f = self.info
        bits = ["%d threads" % self.threads, "%.1f GiB free" % (self.ram / GIB)]
        if f.get("ram_total_gib", 0) > 0:
            bits[-1] += " of %.1f" % f["ram_total_gib"]
        if f.get("mhz", 0) > 0:
            bits.append("%.1f GHz" % (f["mhz"] / 1000.0))
        if f.get("membw_gbs", 0) > 0:
            bits.append("memory %.0f GB/s" % f["membw_gbs"])
        if "avx512" in f:
            bits.append("AVX-512" if f["avx512"] else ("AVX2" if f.get("avx2") else "no AVX2"))
        bits.append("FLINT" if self.flint else "GMP only")
        return ", ".join(bits)

    def describe_model(self):
        measured = ["%d mix%s" % (len(self.t), "" if len(self.t) == 1 else "es")]
        if self.info.get("half", 0) > 0:
            measured.append("growth")
        if self.info.get("pa", 0) > 0:
            measured.append("part cost")
        if self.merge_time:
            measured.append("merge")
        return "time ~ digits^%.2f; a part costs %.2fx a whole run of its size (%.2fx for the last part); measured: %s" % (
            self.exponent, self.part_time[True], self.part_time[False], ", ".join(measured))


# ---- planning ----------------------------------------------------------------

def balance(digits, machines, mixes):
    """Shares that make every part finish at the same moment, none above what
    fits in its machine's RAM. Returns (finish seconds, shares) or None when
    the machines cannot hold the series between them. Parts are in series
    order, so every machine but the last carries P."""
    n = len(machines)
    with_p = [i < n - 1 for i in range(n)]
    caps = [min(1.0, m.max_share(digits, mx, wp)) for m, mx, wp in zip(machines, mixes, with_p)]
    if sum(caps) < 1.0:
        return None

    def shares_at(seconds):
        return [min(c, m.share_for_time(digits, seconds, mx, wp))
                for m, mx, wp, c in zip(machines, mixes, with_p, caps)]

    lo, hi = 0.0, 1.0
    while sum(shares_at(hi)) < 1.0:
        hi *= 2.0
        if hi > 1e12:
            return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sum(shares_at(mid)) < 1.0:
            lo = mid
        else:
            hi = mid
    shares = shares_at(hi)
    total = sum(shares)
    return hi, [s / total for s in shares]


def plan(digits, machines):
    """Best (finish time, shares, mixes) over every choice of mix per machine."""
    best = None
    for mixes in itertools.product(*[m.mixes() for m in machines]):
        got = balance(digits, machines, mixes)
        if got is None:
            continue
        if best is None or got[0] < best[0] - 1e-9:
            best = (got[0], got[1], mixes)
    return best


def fmt_time(s):
    if s < 120:
        return "%.0f s" % s
    if s < 7200:
        return "%.1f min" % (s / 60)
    return "%.1f h" % (s / 3600)


def fmt_pct(x):
    return ("%.1f" % x).rstrip("0").rstrip(".")


def report(digits, machines, merger=None, out=sys.stdout):
    w = out.write
    w("Run: %s digits on %d devices\n\n" % (format(digits, ","), len(machines)))
    for m in machines:
        w("  %-10s %s\n" % (m.name, m.describe()))
        w("  %-10s   %s\n" % ("", m.describe_model()))
    w("\n")

    # What each machine could do alone, for comparison.
    alone = []
    for m in machines:
        fit = [mx for mx in m.mixes() if m.peak_bytes(mx, digits) <= m.ram * RAM_MARGIN]
        if fit:
            mx = min(fit, key=lambda x: m.whole_seconds(digits, x))
            alone.append((m.whole_seconds(digits, mx), m, mx))
            w("  %-10s alone: about %s (mix %d, %.1f GiB)\n" % (
                m.name, fmt_time(alone[-1][0]), mx, m.peak_bytes(mx, digits) / GIB))
        else:
            lean = min(m.mixes(), key=lambda x: m.bytes_per_digit(x))
            w("  %-10s alone: does not fit in RAM (needs %.1f GiB)\n" % (
                m.name, m.peak_bytes(lean, digits) / GIB))
    w("\n")

    # The merge goes to the machine with the most free memory unless one was
    # asked for; it takes the first part, so the files that travel are the
    # smaller, later ones.
    chosen = merger is not None
    if merger is None:
        merger = max(machines, key=lambda m: m.ram)
    ordered = [merger] + [m for m in machines if m is not merger]

    best = plan(digits, ordered)
    if best is None:
        w("These devices cannot hold the run in RAM between them, even on the\n"
          "leanest mix. Largest shares that fit:\n")
        for i, m in enumerate(ordered):
            wp = i < len(ordered) - 1
            lean = max(m.mixes(), key=lambda x: m.max_share(digits, x, wp))
            w("  %-10s %s%% (mix %d)\n" % (m.name, fmt_pct(100 * min(1.0, m.max_share(digits, lean, wp))), lean))
        w("Use fewer digits, add a device, or accept swapping on one of them.\n")
        return 1

    finish, shares, mixes = best
    # Percent boundaries, to one decimal, in series order.
    bounds = [0.0]
    for s in shares[:-1]:
        bounds.append(round(bounds[-1] + 100.0 * s, 1))
    bounds.append(100.0)

    w("Plan\n")
    files = []
    slowest = 0.0
    for i, (m, mx) in enumerate(zip(ordered, mixes)):
        lo, hi = bounds[i], bounds[i + 1]
        if hi - lo <= 0:
            w("  %-10s not used (too slow or too little memory to be worth a share)\n" % m.name)
            continue
        share = (hi - lo) / 100.0
        last = hi >= 100.0
        t = m.part_seconds(digits, share, mx, not last)
        slowest = max(slowest, t)
        mem = m.part_bytes(digits, share, mx, not last)
        size = PART_FILE_BYTES[1 if last else 0] * digits * share
        name = "part-%s-%s.bin" % (fmt_pct(lo), fmt_pct(hi))
        files.append((name, m, size))
        w("  %-10s ./main %d --part %s-%s --mix %d\n" % (m.name, digits, fmt_pct(lo), fmt_pct(hi), mx))
        w("  %-10s   %s%% of the series, about %s, %.1f GiB of %.1f GiB free, writes %s (%.0f MB)\n" % (
            "", fmt_pct(hi - lo), fmt_time(t), mem / GIB, m.ram / GIB, name, size / 1e6))
    w("\n")

    options = merger.merge_options(digits)
    fitting = [o for o in options if o[1] <= merger.ram * RAM_MARGIN]
    t_merge, mem_merge, merge_mix = fitting[0] if fitting else min(options, key=lambda o: o[1])
    w("  %-10s ./main --merge %s --mix %d -b\n" % (merger.name, " ".join(f[0] for f in files), merge_mix))
    w("  %-10s   after copying %s into its output/ folder; about %s, %.1f GiB of %.1f GiB free\n" % (
        "", ", ".join("%s (%.0f MB)" % (f[0], f[2] / 1e6) for f in files if f[1] is not merger) or "nothing",
        fmt_time(t_merge), mem_merge / GIB, merger.ram / GIB))
    if fitting and fitting[0] is not options[0]:
        w("  %-10s   (mix %d would merge in about %s but needs %.1f GiB)\n" % (
            "", options[0][2], fmt_time(options[0][0]), options[0][1] / GIB))
    if not fitting:
        w("  WARNING: even the leanest merge is predicted to need more than %s has free;\n"
          "           it will swap.\n" % merger.name)
        roomier = max(machines, key=lambda m: m.ram)
        if chosen and roomier is not merger:
            other = [o for o in roomier.merge_options(digits) if o[1] <= roomier.ram * RAM_MARGIN]
            if other:
                w("           %s has room for it (%.1f GiB free).\n" % (roomier.name, roomier.ram / GIB))
    w("\n")

    total = slowest + t_merge
    w("Estimated total: %s (parts %s, merge %s), plus the time to copy the files.\n" % (
        fmt_time(total), fmt_time(slowest), fmt_time(t_merge)))
    if alone:
        t_alone, m_alone, _ = min(alone, key=lambda a: a[0])
        if total < t_alone:
            w("Fastest single device (%s): %s, so sharing saves about %.0f%%.\n" % (
                m_alone.name, fmt_time(t_alone), 100.0 * (1.0 - total / t_alone)))
        else:
            w("Fastest single device (%s): %s. Sharing is NOT predicted to be faster here;\n"
              "it only helps if the run does not fit on one device.\n" % (m_alone.name, fmt_time(t_alone)))
    w("\nThese are estimates from a short benchmark. --merge prints how long each part\n"
      "really took and the split that would have balanced them.\n")
    return 0


def ask(prompt):
    sys.stdout.write(prompt)
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        raise SystemExit("\nno input")
    return line.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Plan how to share one pi run between several computers.",
        epilog="Example: planner.py 1G bench-laptop.txt bench-server.txt --merge-on 1")
    ap.add_argument("digits", nargs="?", help="digits of the whole run: 1G, 500M, 2e9")
    ap.add_argument("machines", nargs="*", metavar="BENCH",
                    help="one per computer: the bench-HOSTNAME.txt file that ./main --bench saved, or the "
                         "BENCH line itself in quotes. They become Device 1, Device 2, ...; write "
                         "NAME=file or NAME=\"BENCH ...\" to name one yourself")
    ap.add_argument("--merge-on", metavar="DEVICE",
                    help="which device does the --merge: its number (1, 2, ...) or name. "
                         "Default: the one with the most free memory")
    args = ap.parse_args(argv)

    try:
        if args.digits is None:
            digits = parse_digits(ask("Digits for the whole run (e.g. 1G): "))
            machines = []
            while True:
                name = "Device %d" % (len(machines) + 1)
                line = ask("%s bench file or BENCH line (empty to finish): " % name)
                if not line:
                    break
                machines.append(Machine(name, line))
            if args.merge_on is None and len(machines) > 1:
                args.merge_on = ask("Merge on which device? (number, or empty for the one with most memory): ") or None
        else:
            digits = parse_digits(args.digits)
            machines = []
            for item in args.machines:
                name, line = "Device %d" % (len(machines) + 1), item
                head, sep, rest = item.partition("=")
                if sep and head.strip() and "BENCH" not in head and "/" not in head and "\\" not in head:
                    name, line = head.strip(), rest        # NAME=file or NAME="BENCH ..."
                machines.append(Machine(name, line))
        if len(machines) < 2:
            raise ValueError("give at least two computers (run ./main --bench on each)")
        if len(machines) > 6:
            raise ValueError("at most 6 computers")
        if len(set(m.name for m in machines)) != len(machines):
            raise ValueError("give each computer a different name")
        merger = None
        if args.merge_on is not None:
            key = str(args.merge_on).strip()
            if key.isdigit() and 1 <= int(key) <= len(machines):
                merger = machines[int(key) - 1]
            else:
                named = [m for m in machines if m.name.lower() == key.lower()]
                if not named:
                    raise ValueError("--merge-on %s: no such device (use 1 to %d, or a name)" % (key, len(machines)))
                merger = named[0]
    except ValueError as e:
        sys.stderr.write("planner: %s\n" % e)
        return 2
    return report(digits, machines, merger)


if __name__ == "__main__":
    sys.exit(main())
