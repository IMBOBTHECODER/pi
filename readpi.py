#!/usr/bin/env python3
"""Browse or extract the digits of pi from a file written by ./main.

    python3 readpi.py pi.bin                  # terminal viewer (scroll, jump, search)
    python3 readpi.py pi.bin -n 1000          # print the first 1000 decimals
    python3 readpi.py pi.bin -s 999990 -n 20  # print 20 decimals from position 999990
    python3 readpi.py pi.bin -o pi.txt        # write everything as "3.1415..." text

Reads both the compact binary files (`./main N -b`) and the plain text files
(`./main N -o`). Like ./main, it keeps digit files in the output/ folder: a
bare file name is looked for there if it is not in the current directory, and
bare names it writes go there. Positions are 1-based: position 1 is the first digit after
the point.

Binary layout (little-endian): 8 bytes magic "CHUDPI1\\n", u64 digit count n,
u64 byte count, then floor(pi * 10^n) as that many bytes, least significant
byte first.

A binary file has to be turned into decimal before any digit can be shown.
Small files are converted in Python. Larger ones are handed to `./main
--convert` (looked for next to this script), which is parallel and far faster;
its output goes to a temporary text file beside the input that is deleted on
exit, so browsing a large binary file needs about 1 byte per digit of free
disk while the viewer is open.
"""
import argparse
import atexit
import mmap
import os
import struct
import subprocess
import sys
import tempfile

MAGIC = b"CHUDPI1\n"
PY_CONVERT_MAX = 2_000_000      # convert in Python up to this many digits
OUT_DIR = "output"              # where ./main puts bare output names; same rule here


def in_out_dir(name):
    """Where to write `name`: bare names go into OUT_DIR (created if needed)."""
    if os.path.dirname(name):
        return name
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def find_input(name):
    """Where to read `name`: a bare name missing here is looked for in OUT_DIR."""
    if not os.path.dirname(name) and not os.path.exists(name):
        alt = os.path.join(OUT_DIR, name)
        if os.path.exists(alt):
            return alt
    return name

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)          # lift Python's 4300-digit str() limit


# ---- loading ---------------------------------------------------------------

class Digits:
    """The decimals of pi as a random-access byte string (position 1 = index 0)."""

    def __init__(self, data, offset, n, source):
        self.data, self.offset, self.n, self.source = data, offset, n, source

    def get(self, start, count):
        """`count` decimals from 1-based position `start`, clipped to the file."""
        start = max(1, start)
        end = min(self.n, start + count - 1)
        if end < start:
            return ""
        a = self.offset + start - 1
        return bytes(self.data[a:a + end - start + 1]).decode("ascii")

    def find(self, pattern, start, forward=True):
        """Position of the next match at/after `start` (or last one before it), or 0."""
        pat = pattern.encode("ascii")
        lo, hi = self.offset, self.offset + self.n
        if forward:
            i = self.data.find(pat, self.offset + max(1, start) - 1, hi)
        else:
            i = self.data.rfind(pat, lo, min(hi, self.offset + start - 1 + len(pat)))
        return 0 if i < 0 else i - self.offset + 1


def _convert_with_main(path, n, say):
    """Decimal text of a binary file via ./main --convert, as an mmap. None if unavailable."""
    here = os.path.dirname(os.path.abspath(__file__))
    exe = os.path.join(here, "main")
    if not os.path.isfile(exe):
        return None
    fd, tmp = tempfile.mkstemp(prefix=".readpi-", suffix=".txt",
                               dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    atexit.register(lambda: os.path.exists(tmp) and os.remove(tmp))
    say(f"converting {n:,} digits to decimal with ./main --convert ...")
    try:
        subprocess.run([exe, "--convert", path, "-o", tmp], check=True,
                       stdout=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None                         # e.g. a Linux ./main under Windows Python
    f = open(tmp, "rb")
    return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


def load(path, say=lambda msg: print(msg, file=sys.stderr)):
    """Open a binary or text pi file and return a Digits."""
    try:
        f = open(path, "rb")
    except OSError as e:
        sys.exit(f"{path}: {e.strerror}")
    head = f.read(24)

    if head[:2] == b"3.":                   # plain text from ./main -o
        if os.path.getsize(path) < 3:
            sys.exit(f"{path}: no digits in file")
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = len(data) - 2
        while n > 0 and data[2 + n - 1] in b"\r\n":
            n -= 1
        return Digits(data, 2, n, "text")

    if len(head) != 24 or head[:8] != MAGIC:
        sys.exit(f"{path}: not a pi file (expected ./main -b or -o output)")
    n, nbytes = struct.unpack("<QQ", head[8:])
    if os.path.getsize(path) != 24 + nbytes:
        sys.exit(f"{path}: file is truncated or damaged")

    if n > PY_CONVERT_MAX:
        data = _convert_with_main(path, n, say)
        if data is not None:
            if len(data) < n + 2 or data[:2] != b"3.":
                sys.exit(f"{path}: conversion produced unexpected output")
            return Digits(data, 2, n, "binary")
        say(f"./main not usable here: converting {n:,} digits in Python, this is slow ...")

    x = int.from_bytes(f.read(nbytes), "little")
    try:
        import gmpy2
        s = gmpy2.mpz(x).digits()
    except ImportError:
        s = str(x)
    if len(s) != n + 1 or s[0] != "3":
        sys.exit(f"{path}: contents are not floor(pi * 10^n)")
    return Digits(s.encode("ascii"), 1, n, "binary")


def parse_position(text, n):
    """'1000', '1,000,000', '2.5M', '1e6', '25%' -> a position in 1..n, or None."""
    t = text.strip().replace(",", "").replace("_", "")
    if not t:
        return None
    try:
        if t.endswith("%"):
            v = float(t[:-1]) / 100.0 * n
        else:
            mult = {"k": 1e3, "m": 1e6, "g": 1e9}.get(t[-1].lower())
            v = float(t[:-1]) * mult if mult else float(t)
    except ValueError:
        return None
    return min(n, max(1, int(round(v))))


# ---- terminal viewer -------------------------------------------------------

HELP = " Up/Down PgUp/PgDn Home/End move   g go to   / search   n/N next/prev   e export   q quit "


def run_viewer(stdscr, d, path):
    import curses
    curses.curs_set(0)
    curses.use_default_colors()
    stdscr.keypad(True)

    top = 0                 # index of the first row shown
    message = ""
    match = (0, 0)          # (position, length) of the highlighted search hit
    pattern = ""

    def layout():
        h, w = stdscr.getmaxyx()
        gutter = len(f"{d.n:,}") + 2
        groups = max(1, (w - gutter - 1) // 11)
        return h, w, gutter, groups * 10, max(1, h - 3)

    def prompt(label):
        """One line of input on the status row. Returns None on Esc."""
        h, w = stdscr.getmaxyx()
        curses.curs_set(1)
        buf = ""
        while True:
            stdscr.move(h - 2, 0)
            stdscr.clrtoeol()
            stdscr.addnstr(h - 2, 0, f" {label}{buf}", w - 1, curses.A_BOLD)
            stdscr.refresh()
            k = stdscr.get_wch()
            if k in ("\n", "\r") or k == curses.KEY_ENTER:
                break
            if k == "\x1b":
                buf = None
                break
            if k in ("\x7f", "\b") or k == curses.KEY_BACKSPACE:
                buf = buf[:-1]
            elif isinstance(k, str) and k.isprintable():
                buf += k
        curses.curs_set(0)
        return buf

    def show(pos, per_row, rows):
        """Scroll so that `pos` sits about a third of the way down."""
        return max(0, (pos - 1) // per_row - rows // 3)

    while True:
        h, w, gutter, per_row, rows = layout()
        total_rows = (d.n + per_row - 1) // per_row
        top = max(0, min(top, max(0, total_rows - rows)))
        first = top * per_row + 1
        last = min(d.n, first + rows * per_row - 1)

        stdscr.erase()
        title = f" readpi   {os.path.basename(path)} ({d.source})   {d.n:,} decimals of pi   3."
        stdscr.addnstr(0, 0, title.ljust(w), w - 1, curses.A_REVERSE)
        text = d.get(first, rows * per_row)
        for r in range(rows):
            chunk = text[r * per_row:(r + 1) * per_row]
            if not chunk:
                break
            pos = first + r * per_row
            stdscr.addnstr(1 + r, 0, f"{pos:>{gutter - 1},}", w - 1, curses.A_DIM)
            spaced = " ".join(chunk[i:i + 10] for i in range(0, len(chunk), 10))
            stdscr.addnstr(1 + r, gutter, spaced, max(0, w - gutter - 1))
            # highlight the part of the search hit that falls on this row
            lo, hi = max(match[0], pos), min(match[0] + match[1], pos + len(chunk))
            for q in range(lo, hi):
                i = q - pos
                x = gutter + i + i // 10
                if x < w - 1:
                    stdscr.chgat(1 + r, x, 1, curses.A_REVERSE | curses.A_BOLD)
        pct = 100.0 * last / d.n
        status = f" positions {first:,} - {last:,}  ({pct:.1f}%)"
        if message:
            status += f"   |   {message}"
        stdscr.addnstr(h - 2, 0, status, w - 1, curses.A_BOLD)
        stdscr.addnstr(h - 1, 0, HELP.ljust(w), w - 1, curses.A_REVERSE)
        stdscr.refresh()

        k = stdscr.get_wch()
        message = ""
        if k in ("q", "Q", "\x1b"):
            return
        elif k == curses.KEY_RESIZE:
            top = (first - 1) // layout()[3]          # keep the same digits in view
        elif k in (curses.KEY_DOWN, "j"):
            top += 1
        elif k in (curses.KEY_UP, "k"):
            top -= 1
        elif k in (curses.KEY_NPAGE, " ", "f"):
            top += rows
        elif k in (curses.KEY_PPAGE, "b"):
            top -= rows
        elif k in (curses.KEY_HOME, "<"):
            top = 0
        elif k in (curses.KEY_END, ">"):
            top = total_rows
        elif k == "g":
            ans = prompt("go to position (e.g. 1000000, 2.5M, 50%): ")
            pos = parse_position(ans, d.n) if ans else None
            if pos:
                top = (pos - 1) // per_row
                match = (pos, 1)
                message = f"position {pos:,} is highlighted"
            elif ans:
                message = f"not a position: {ans}"
        elif k in ("/", "n", "N"):
            if k == "/":
                ans = prompt("search for digits: ")
                if not ans:
                    continue
                if not ans.isdigit():
                    message = "search takes digits only"
                    continue
                pattern, start, forward = ans, first, True
            else:
                if not pattern:
                    message = "no search yet: press /"
                    continue
                forward = k == "n"
                start = match[0] + 1 if forward else match[0] - 1
                if match[1] == 0 or match[0] == 0:
                    start = first
            hit = d.find(pattern, start, forward) if 1 <= start <= d.n else 0
            if hit:
                match = (hit, len(pattern))
                top = show(hit, per_row, rows)
                message = f"'{pattern}' found at position {hit:,}"
            else:
                message = f"'{pattern}' not found {'after' if forward else 'before'} here"
        elif k == "e":
            a = prompt(f"export from position [{first:,}]: ")
            if a is None:
                continue
            start = parse_position(a, d.n) if a else first
            c = prompt("how many digits [1000]: ")
            if c is None:
                continue
            count = parse_position(c, d.n) if c else min(1000, d.n)
            name = prompt("file name [digits.txt]: ")
            if name is None:
                continue
            name = in_out_dir(name.strip() or "digits.txt")
            if not start or not count:
                message = "export cancelled: not a number"
                continue
            try:
                with open(name, "w") as out:
                    out.write(("3." if start == 1 else "") + d.get(start, count) + "\n")
                got = min(count, d.n - start + 1)
                message = f"wrote {got:,} digits from position {start:,} to {name}"
            except OSError as e:
                message = f"{name}: {e.strerror}"


# ---- command line ----------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Browse or extract digits of pi from a ./main -b (binary) or -o (text) file. "
                    "With only a file name, opens a terminal viewer.")
    ap.add_argument("file")
    ap.add_argument("-s", "--start", metavar="POS", help="first decimal position (1-based); "
                    "accepts 1000000, 2.5M, 50%%")
    ap.add_argument("-n", "--count", metavar="N", help="how many decimals to print (default 50)")
    ap.add_argument("-o", "--out", metavar="TXT", help="write all digits as text to TXT")
    args = ap.parse_args()

    args.file = find_input(args.file)
    d = load(args.file)

    if args.out:
        args.out = in_out_dir(args.out)
        with open(args.out, "w") as f:
            f.write("3.")
            step = 1 << 24
            for pos in range(1, d.n + 1, step):
                f.write(d.get(pos, step))
            f.write("\n")
        print(f"wrote {d.n:,} digits to {args.out}", file=sys.stderr)
        return

    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if args.start is None and args.count is None and interactive:
        try:
            import curses
        except ImportError:
            sys.exit("the viewer needs the curses module (on Windows: pip install windows-curses);"
                     " use -s / -n to print digits instead")
        curses.wrapper(run_viewer, d, args.file)
        return

    start = parse_position(args.start, d.n) if args.start else 1
    count = parse_position(args.count, d.n) if args.count else 50
    if start is None or count is None:
        sys.exit("-s and -n take numbers such as 1000000, 2.5M or 50%")
    print(f"{args.file}: {d.n:,} decimal digits of pi", file=sys.stderr)
    print(("3." if start == 1 else "") + d.get(start, count))


if __name__ == "__main__":
    main()
