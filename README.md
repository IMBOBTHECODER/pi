# Chudnovsky π

Compute pi to specified precision with Chudnovsky Algorithm. Using optimisation 
such as **binary splitting**, **parallelisation (OpenMP)**, **GMP**, ...

## Installation

You need a C++ compiler with OpenMP (**g++** or **clang++**) and **GMP**. On
Windows, build under WSL.

**Compiler**

```sh
sudo apt update && sudo apt install g++ make m4          # Debian / Ubuntu / WSL
sudo dnf install gcc-c++ make m4                         # Fedora / RHEL
sudo pacman -S gcc make m4                               # Arch
brew install gcc gmp   # macOS: Apple Clang has no OpenMP, build with g++-14
```

**GMP — build it yourself.** Distro `libgmp-dev` is compiled for a generic
baseline CPU and ships generic FFT thresholds. Nearly all of this program's time
is inside GMP, so a tuned local build is worth more than any compiler flag here.

```sh
curl -O https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz
tar xf gmp-6.3.0.tar.xz && cd gmp-6.3.0
./configure --enable-cxx --enable-fat=no --build=native
make -j"$(nproc)"
make check                  # do not skip this — GMP is the whole computation
sudo make install           # installs to /usr/local
sudo ldconfig
```

`--build=native` lets configure pick the CPU-specific assembly path instead of a
generic one. Optionally follow with `make tune` in `tune/` and rebuild with the
thresholds it prints; that is where the FFT-crossover gains come from.

The install lands in `/usr/local/{include,lib}`, which is why the build line
below passes `-I/usr/local/include -L/usr/local/lib` and an rpath — without the
rpath the linker finds your build but the loader still picks up the distro one at
runtime. If you would rather use the packaged GMP, install `libgmp-dev` (or
`gmp-devel` / `gmp`) and drop those three flags.

Check it worked:

```sh
g++ --version
echo '#include <gmp.h>' | g++ -I/usr/local/include -x c++ -E - >/dev/null
```

The `chudnovsky.py` prototype is optional. It needs Python 3 and `gmpy2` — see `requirements.txt`:
```sh
pip install -r requirements.txt        # gmpy2 needs libgmp-dev installed first
```

## Build

`build.sh` builds `./main`. Without FLINT it runs this:

```sh
g++ -O3 -march=native -DNDEBUG chudnovsky.cpp     -I/usr/local/include -L/usr/local/lib -Wl,-rpath=/usr/local/lib     -lgmp -fopenmp -o main
ldd main | grep gmp        # must show /usr/local/lib, not /usr/lib/x86_64-linux-gnu
```

- **`-fopenmp` is required** for any parallelism. Without it every `#pragma omp`
  is ignored and the whole program runs single-threaded (correct, just slow).
- The `-I` / `-L` / `-rpath` trio points at the locally built GMP. **Check `ldd`
  every time** — if the loader silently falls back to the distro library your
  benchmark numbers are measuring the wrong thing.
- On a packaged GMP, drop those three flags and just link `-lgmp`.

### Optional: FLINT

When `build.sh` finds a static [FLINT 3](https://flintlib.org) under
`$FLINT_DIR` (default `~/opt/flint`) it adds `-DUSE_FLINT` and links it in. The
same `main` can then send multiplies of 2048+ limbs, the final division and
the square root to FLINT's `fft_small`. The digits are identical; the trade is
speed for memory, and it is a dial rather than a switch:

| mix (100M digits, 16 threads)                      | time    | peak memory |
|----------------------------------------------------|---------|-------------|
| 0: FLINT everywhere                                | 15-16 s | 2.8 GiB     |
| 1: FLINT, root merge one product at a time         | 15.5-17 s | 1.75 GiB  |
| 2: FLINT, root on GMP, top 3 merges one at a time  | 21-22 s | 1.06 GiB    |
| 3: GMP only                                        | 29 s    | 1.50 GiB    |

(i5-13500H, WSL2 with 12 GB, GMP 6.3.0 and FLINT 3.6.0 both built locally.)
Nearly all of FLINT's extra memory is the merge at the root -- three root-sized
products at once, each with its FFT scratch. Running those products one after
the other gives most of it back for almost no time, because one FLINT product
on every core is about as fast as three sharing them. The leanest mix also
moves the root product to GMP and sequences the next two levels, and ends up
under GMP's own peak at three quarters of GMP's time.

Before each run the program predicts the peak for each mix from the digit
count and thread count, and takes the one with the most FLINT that fits in
free RAM (plus at most 1 GiB of swap). The banner says which:

```
Engine:  FLINT (fits in free RAM) | predicted peak 3.3 GiB
Engine:  FLINT, root merge one product at a time (most FLINT that fits in free RAM) | predicted peak 9.9 GiB, all-FLINT would need 16.4 GiB
```

`--mix N` picks any row of the table by its number (`--mix 0` is FLINT
everywhere, `--mix 3` is GMP only). GMP only is never chosen automatically:
the leanest mix needs less memory and is faster.

When even the chosen mix is predicted not to fit in free RAM, the program
turns on **swap hints** (`--hints` / `--no-hints` force them): it tells the
kernel which big operands are idle, so those are paged out ahead of memory in
use, and asks for them back in one sweep just before they are needed. They
work together with the one-at-a-time merges, which leave operands idle for
seconds. Measured by capping memory with a cgroup (all FLINT, 16 threads):

| run under a memory cap             | all products at once | one at a time | one at a time + hints |
|------------------------------------|----------------------|---------------|-----------------------|
| 100M digits, 1300 MiB (scratch build, 3 rounds) | 53, 39, 47 s | 58, 27, 25 s | 19, 21, 20 s |
| 100M digits, 1300 MiB (this program, 2 rounds)  | 52, 62 s     | 49, 34 s     | 38, 25 s     |
| 250M digits, 3300 MiB (scratch build)           | 182 s        | 67 s         | 53 s         |

against 15-16 s for 100M with no cap. Swapped runs vary a lot from one to the
next, so read these as "about twice as fast", not to the second. On the
leanest mix the hints showed no gain in the one pair measured (38 s without,
40 s with, at 800 MiB).

Fitting in RAM is what matters. Past it, FLINT thrashes: an early all-FLINT
build at 450M digits took 1420 s swapping, against 153 s for GMP. Under WSL
the "free RAM" the program sees is the VM's, which Windows may not be able to
back: with Windows short of memory, a 450M run predicted (correctly) at 9.5 GiB
took 594 s because the host was paging the VM. The same run with Windows'
other programs closed took about 90 s and 8.4 GiB (on the earlier mix "FLINT
with the root merge on GMP"), against 153 s and 8.3 GiB for GMP only. Size `memory=` in `.wslconfig` to
what Windows can really spare.

FLINT must be built from source: `fft_small` needs AVX2, which configure only
enables when it detects it on the build machine. It needs MPFR
(`libmpfr-dev`).

```sh
curl -LO https://github.com/flintlib/flint/releases/download/v3.6.0/flint-3.6.0.tar.gz
tar xf flint-3.6.0.tar.gz && cd flint-3.6.0
./configure --prefix=$HOME/opt/flint --with-gmp=/usr/local --disable-shared
make -j"$(nproc)" && make install
grep FLINT_HAVE_FFT_SMALL src/flint-config.h    # must be defined to 1
```

## Run

```
./main                     # prompts for a digit count
./main 50M                 # 50M digits; k/M/G suffixes and 1e8 also work
./main 1M -o               # also write the digits to pi.txt
./main 1M -o digits.txt    # ...or to a name you choose
./main 1M -x               # pi in hexadecimal, to pi-hex.txt
./main 50M -t 8            # cap OpenMP at 8 threads
./main -h                  # full option list
```

`-p` / `--print` are aliases for `-o` / `--out`. Options take their value joined
or separated: `-t 8` and `-t=8` both work, `-t8` does not.

Digit files go into an `output/` folder (created in the current directory when
needed, and git-ignored): `-o` writes `output/pi.txt`, `-o run3.txt` writes
`output/run3.txt`. A name with a directory in it — `./x.txt`, `../x.txt`,
`/tmp/x.txt` — is used as written. `--convert` and `readpi.py` look in
`output/` for a bare name that is not in the current directory.

While it runs, one line at the bottom of the terminal shows what it is doing
and roughly how far along it is:

```
  binary splitting   [##########..........]  52%  8.2 s  swap 1.2 GiB
```

The percentage comes from a model of the work, not from a clock, so it moves
unevenly: it pauses for a few seconds while the largest multiplications run,
and the steps after the series (final multiply and division, writing files)
show only their elapsed time. The line is drawn only when the terminal shows
stderr, never into a file you redirect to; `--no-progress` turns it off. What
stays on screen at the end is the summary:

```
CPU:              13th Gen Intel(R) Core(TM) i5-13500H
Threads:          16 OpenMP | 16 logical | 8 cores (as reported)
Memory:           11.7 GiB total | 10.8 GiB available | 25.0 GiB swap
Engine:           mix 1, FLINT, root merge one product at a time
                  most FLINT that fits in free RAM | predicted peak 2.4 GiB (all-FLINT: 3.3 GiB)
Run:              100,000,000 digits -> output/pi.txt

binary splitting: 17.56 s
text output:      7.309 s  (output/pi.txt)
total:            24.87 s
peak memory:      1.73 GiB (1774 MiB)
swap:             none
```

### Swap use

Each run also prints its swap use when the system has swap (Linux only):

```
peak memory:      400.7 MiB
swap:             peak 403.9 MiB of this run in swap; swap space in use rose by up to 524.3 MiB
                  threads waited for the disk 82863 times
```

The first figure is the most of the run's own memory that was in swap at once.
The second is how far the swap file's use grew, which is higher because a page
read back from swap keeps its slot; it would also include other programs'
pages pushed out meanwhile. The waits are major page faults: each is a thread
stopped until the disk delivered a page, the figure the swap hints are meant to
reduce. A run that never touched swap prints `swap: none`. Both peaks are
sampled every 10 ms; checked against the kernel's own figures they were within
3 MiB. `--bench` warns if any of its steps swapped, since its times are then
too slow to plan with.

### Compact binary output

Decimal text costs one byte per digit. `-b` stores the integer
`floor(pi * 10^n)` itself instead, at 0.415 bytes per digit (1 billion digits
in 415 MB rather than 1 GB). Pi's digits do not compress, so that is as small
as a lossless file gets; hex text would be 0.83 and base 85 0.52 bytes per
digit. It also skips the decimal conversion at the end of the run.

```
./main 1G -b                    # write pi.bin (or -b NAME)
./main --convert pi.bin         # pi.bin -> pi.txt as "3.1415...", computes nothing
./main --convert pi.bin -o x.txt
python3 readpi.py pi.bin                  # terminal viewer
python3 readpi.py pi.bin -n 100           # print the first 100 decimals
python3 readpi.py pi.bin -s 1M -n 20      # print 20 decimals from position 1,000,000
python3 readpi.py pi.bin -o pi.txt        # whole file as text
```

`readpi.py` reads both the binary and the text files. With only a file name it
opens a viewer in the terminal: arrow keys and PgUp/PgDn scroll, `g` jumps to a
position (`1000000`, `2.5M`, `50%`), `/` searches for a digit string with `n` /
`N` for the next and previous hit, `e` exports a range to a file, `q` quits.
For a binary file of more than 2 million digits it runs `./main --convert`
into a temporary text file next to the input (removed on exit), so the viewer
needs about one byte per digit of free disk while it is open.

### Hexadecimal output

`-x` (or `--hex`) also writes pi in base 16, `3.243F6A8885A308D3...`, to
`output/pi-hex.txt` (or `-x NAME`). It works on a normal run, on `--merge`, and
on a binary file with `--convert`:

```
./main 50M -x                       # 50M decimals' worth: 41,524,093 hex digits
./main 50M -o -x                    # decimal and hex
./main --convert pi.bin -x          # pi.bin -> pi-hex.txt only
./main --convert pi.bin -o -x       # both
```

`n` decimal digits give about `0.83 n` hex digits (`n * log16(10)`, less 8 so
every digit written is certain). The hex digits are worked out from
`floor(pi * 10^n)`: one division by `10^n`, then GMP prints base 16 in linear
time. At 50M digits that took 2.3 s, against 5.6 s for decimal text, and did not
raise the peak memory. The program checks that the
digits cannot change within the decimal result's rounding error and drops any
trailing digit that could. Checked against hex digits of pi worked out
independently with Machin's formula (40,000 digits), on every mix, the
GMP-only build, `--convert` and `--merge`. `readpi.py` does not read hex files.

The file is a 24-byte header (magic `CHUDPI1
`, digit count and payload size
as little-endian 64-bit integers) followed by the integer, least significant
byte first.

### Sharing a run between computers

The two halves of the binary-splitting tree are independent, so different
machines can each compute a share of the series and one of them finishes:

```sh
./main 1G --part 0-48.6        # computer A: the first 48.6% of the terms
./main 1G --part 48.6-100      # computer B: the rest
# copy B's output/part-48.6-100.bin into A's output/
./main --merge part-0-48.6.bin part-48.6-100.bin -b     # join, finish, write pi.bin
```

**Choosing the shares.** Run `./main --bench` on each machine, with other
programs closed (1-2 minutes). At 50M digits it measures:

- the time and peak memory of a whole run on every mix;
- a whole run at half the size, for how time grows with size;
- the two halves as parts, and their merge on each kind of mix, for what a
  part and a merge cost on that machine next to its whole runs;
- memory bandwidth, clock speed, AVX2/AVX-512, free and total RAM.

It ends with one line starting `BENCH` that carries all of it, also saved as
`output/bench-HOSTNAME.txt`. Give the planner the files or the lines:

```sh
python3 planner.py 1G bench-laptop.txt bench-server.txt
python3 planner.py 1G "BENCH v=3 digits=..." "BENCH v=3 digits=..."
```

The machines are called Device 1, Device 2, ... in the order given. It prints
the `--part` command and mix for each, sized so the parts finish together and
each fits in that device's free RAM, and compares the total with the fastest
single device. The `--merge` goes to the device with the most free memory;
`--merge-on 1` (a device number) puts it elsewhere, and the planner warns if
the merge is not expected to fit there. Run with no arguments it asks for the
same things one by one.

**Feedback.** Each part file records how long it took, so `--merge` can print
the timings and the split that would have balanced them, without the machines
having to talk to each other:

```
Part:    0.0-48.6% took 131.0 s
Part:    48.6-100.0% took 96.4 s
         to finish together next time: --part 0.0-41.0, --part 41.0-100.0
```

Notes:

- Every machine must be given the **same digit count**; the term boundaries
  are derived from it and `--merge` refuses parts that do not line up, overlap,
  leave a gap, or fail their checksum. Any number of parts works, in any order
  on the `--merge` line.
- Build the program on each machine; a `-march=native` binary from one CPU may
  not run on another. The part files are portable, and the machines can use
  different mixes, thread counts, or a build without FLINT.
- A part file is about 1.3 bytes per digit of its share, 1.05 for the last
  part (which carries no `P`).
- Only the tree is shared out; the merge, square root, division and output
  still run on one machine, so two machines are well short of twice as fast.
  Measured at 100M digits on one machine: whole run 14.7 s; the two half parts
  6.7 s and 6.2 s; merge and finish 5.7 s.
- How good the plan is: checked on one machine by predicting, from its 50M
  benchmark alone, twenty actual runs at 25M-200M (whole runs, parts of 25-75%
  on every mix, merges). Times were within -7% to +14%, 5% off on average.
  Memory was never under-predicted and was 4-66% over, on purpose: peaks vary
  between identical runs (one 200M run took 4647 MiB where two others took
  3505), and a part that swaps costs far more than a slightly smaller share.
  Nothing has been checked across two different machines yet, so treat the
  first plan as a starting point and let the feedback line correct it.
- The planner uses each machine's measured times and memory. Clock speed,
  memory bandwidth and AVX are shown but not used: the timings already contain
  their effect.

## Design

How the algorithm, parallelism, and preallocation bounds work — and why — is in
**[DESIGN.md](DESIGN.md)**.

## Files

- `chudnovsky.cpp` — the C++/GMP implementation (incremental + binary splitting).
- `build.sh` — the build line above, including the local-GMP paths.
- `readpi.py` — reads the binary files written with `-b`.
- `chudnovsky.py` — the original Python/gmpy2 prototypes.
- `requirements.txt` — Python dependency (`gmpy2`) for the prototype.
- `DESIGN.md` — algorithm, optimisations, and derivations.


# Design

Algorithm, parallelism, and preallocation details for the Chudnovsky π
implementation. For installation, build, and usage see [README.md](README.md).

## Algorithm

π from the Chudnovsky series is `426880·√10005·Q / T`, where `(P, Q, T)` is the
**binary-split reduction** of the first `N ≈ digits/14.18` terms.

### Binary splitting

The sum of terms `[lo, hi)` is kept as one exact fraction `T/Q` (`P` is a helper
product), so a whole range collapses to integer multiplies with a **single
division at the very end** instead of one division per term. Each range is a
triple `(P, Q, T)`; two adjacent ranges merge as:

```
P = left.P · right.P
Q = left.Q · right.Q
T = left.T · right.Q + left.P · right.T
```

The `T` rule: putting both sub-sums over the common denominator `Q = left.Q·right.Q`
scales the left numerator by `right.Q`; the right terms sit further along the
series so they already carry a factor of `left.P`. A single term `k` seeds the
recursion:

```
p(k) = -(6k-5)(2k-1)(6k-1)
q(k) = k³·C3/24                (C3 = 640320³, so C3/24 = 10939058860032000)
T(k) = (545140134k + 13591409)·p(k)
```

The recursion is a balanced binary tree, so subtrees are independent — that's
what makes it parallelisable.

### Why the leaf is reduced

Read straight off the series, the seeds are

```
p(k) = -(6k)(6k-1)(6k-2)(6k-3)(6k-4)(6k-5)
q(k) = (3k-2)(3k-1)(3k)·k³·C3
```

but these share a large factor. Since `(6k)(6k-2)(6k-4) = 8(3k)(3k-1)(3k-2)` and
`(6k-3) = 3(2k-1)`, the whole `(3k)(3k-1)(3k-2)` cancels and `8·3 = 24` divides out
of `C3`:

```
p(k)/q(k) = -24(6k-5)(2k-1)(6k-1) / (k³·C3) = -(6k-5)(2k-1)(6k-1) / (k³·C3/24)
```

Only the **ratio** `p(k)/q(k)` affects `T/Q`, so `T(0,N)/Q(0,N)` is the identical
rational number and the final `426880·√10005·Q/T` is untouched. But the operands
shrink: `q(k)` drops from `6·log₂k + 63` bits to `3·log₂k + 54`, roughly halving
every multiply in the tree. Measured at 10M digits: peak RSS 386 → 277 MB, compute
8.27 → 5.71 s. (`C3` is divisible by 24, so `C3/24` is exact.)

### All-integer final step

To stay on GMP's fast integer paths (no `mpf`), work at `D = digits + GUARD`
digits and scale by `10^D`:

```
S       = floor(sqrt(10005 · 10^(2D)))   ~ sqrt(10005) · 10^D
pi·10^D ~ 426880 · Q · S / T
```

`GUARD = 16` extra digits absorb the floor errors from the integer sqrt and
division; they're divided back off at the end.

## Optimisations

**Reduced leaf.** The single biggest win — see *Why the leaf is reduced* above.

**Parallel tree.** Subtrees run as OpenMP tasks for the top `par_depth` levels
(`log2(threads) + 2`, ~4 tasks/core), then serially. `par_depth` is also capped so
no leaf task falls below `MIN_LEAF` terms; this single depth is the only
granularity knob. It is also the main **memory/speed dial**: each level keeps
roughly one root's worth of triples live at once (~24 MB at 10M digits), because in
a parallel descent both children are being filled and so both must be allocated.
Sibling subtrees are close to work-balanced despite unequal operand sizes (~6%
apart at the root, ~20% at depth 6), so coarser tasks cost less speed than the
oversubscription suggests.

**Skip P on the right spine (`need_p`).** `T` needs only the *left* child's `P`,
so a right child needs its `P` only if its parent does. The root's `P` is never
used, so `need_p` stays false down the entire rightmost spine, skipping the
largest `P` multiplies in the tree.

**Overlap the sqrt.** `S` depends only on the precision, not on the series, so
it runs as a sibling task alongside the tree — its `O(M(n))` cost is hidden
behind the tree's serial top-level merges instead of adding to the critical path.

**Parallel merge near the root.** A node's four merge multiplies are independent
(distinct outputs, read-only inputs). For nodes whose operands exceed
`COMBINE_PAR_BITS`, they run as parallel tasks — attacking the serial root merge
that otherwise caps scaling.

**FLINT for the large products (optional, `USE_FLINT`).** GMP's large multiply is
a single-threaded Schönhage–Strassen FFT; FLINT's `fft_small` is a vectorised
multi-prime FFT. Measured one-on-one on equal-size operands, single thread,
FLINT is 0.8× GMP's speed at 1k limbs, 1.3× at 2k, 1.7× at 8k, 2.5× at 500k and
3.1× at 16M limbs, so `big_mul` switches at 2048 limbs and leaves the leaves on
GMP. FLINT's thread count is thread-local and defaults to one, which is what a
product inside a busy subtree should use; only merges in the task levels get
more, the cores split evenly across the products running at that level. The
final `Q·S` and the division (FLINT's Newton division) get every core. At 50M
digits that takes the tree from 9.6 s to 6.5 s, `Q·S` from 1.5 s to 0.4 s and
the division from 1.9 s to 0.6 s. The cost is memory, about twice GMP's peak
if FLINT is used everywhere -- but almost all of that is the root merge, so
the program keeps the top of the tree on GMP when memory is short (see the
Build section).

The square root goes through FLINT as well: `sqrt(10005)` as an `arb` ball by
Newton iteration, scaled by an exact `10^D` and floored, accepted only when the
ball pins down one integer (otherwise it falls back to `mpz_sqrt`, so the
digits cannot change). Alone on one thread at 50M digits it takes 0.9 s against
2.5 s for GMP. Inside the program it shares cores with the tree and takes about
3 s, well clear of the tree's ~7 s, so it no longer limits anything. Giving it
4 or 8 FLINT threads was measured and made no difference to the total — it only
takes cores from the tree — so it stays on one.

**Trim before the final step.** `Q` and `T` leave the tree about 2.4x longer
than the answer (each term adds ~35 digits to `Q` but 14.18 to pi), and only
their ratio is used. Dropping the same low bits from both, down to the working
precision plus 64 bits, changes the result by under 2^-37 of a unit -- far
inside what `GUARD` already covers -- and halves the `Q*S` multiply: 3.9 s to
1.85 s at 100M digits on GMP, 1.3 s to 0.5 s on FLINT. The division is
unchanged; its cost follows the quotient's size, not the divisor's.

**Memory handed back promptly.** Two changes, both about memory that had
already been freed but was still held. glibc raises its mmap threshold each
time a large block is freed, after which blocks that size are kept on the heap;
pinning it at 256 KiB (`mallopt` in `main`) sends every large operand straight
back to the system: GMP 2.39 to 1.53 GiB at 100M digits, for about 3-4% more
time. And FLINT's `fft_small` keeps a per-thread scratch buffer that only
grows, so after the big merges had moved across the OpenMP threads every
thread held a root-sized one; releasing it after large products
(`flint_release_scratch`) took FLINT from 7.0 to 3.5 GiB at 100M digits with
no measurable cost, 2.9 GiB with both.

**Preallocated triples.** Each `mpz_t` in a `Triple` is `mpz_init2`'d to an upper
bound on its final size, so the merge multiplies never reallocate. See below.

**Release consumed operands.** `Q`, `S` and `T` are each ~2× the output length and
die the moment the final `426880·Q·S/T` consumes them, so their storage goes back
before the next step allocates. `S` is a local and clears outright; `Q` and `T`
belong to the `Triple` destructor, so `Triple::release` shrinks them to GMP's
minimum (`mpz_realloc2(x, 1)`) instead — an `mpz_clear` here would double-free,
since GMP leaves the struct dangling rather than resetting it. This trims the tail,
not the peak: by this point the tree has unwound.

**Convert the output whole.** `floor(pi·10^n)` is *already* the digit string —
"3" followed by exactly n decimals — so `write_pi` converts it at width `n+1` and
inserts the point, rather than building `10^n` and taking a remainder to split the
fractional part off first. That drops two n-digit numbers and an `O(M(n))` division.

**Parallel base-10 conversion.** `mpn_get_str` is subquadratic but
single-threaded, so output splits the number by powers of `10^(2^k)` (precomputed
by squaring) and converts halves as OpenMP tasks.

**Process priority.** `main` raises the OS scheduling priority (Windows
`HIGH_PRIORITY_CLASS` / POSIX `nice`) to reduce preemption on a busy machine.
This does not speed up the math itself.

## Preallocation bounds (`p_bits` / `q_bits` / `t_bits`)

Each field's bit length for a range `[lo, hi)` is bounded from the per-term
factors. Per term:

- `p(k) < 72k³`      → `< 3·log₂k + 7` bits   (`log₂ 72 = 6.17`)
- `q(k) = k³·C3/24`  → `< 3·log₂k + 54` bits  (`log₂(C3/24) = 53.28`)

Summing an increasing function is bounded by its integral, so

```
P, Q bits < 3·∫_lo^hi log₂x dx + const·count + guard
```

which is exactly `p_bits`/`q_bits`. The integral is evaluated as `F(hi) − F(lo)`
over the antiderivative `F(x) = x·log₂x − x/ln2`, clamped at `x = 1` since term 0
is trivial and `log₂0` is undefined. A node's two child ranges meet at `mid`, so
`F(mid)` serves both — three `log₂` calls per node rather than four.

For `T`, expanding the merge gives `T = Σ a(j)·P_{[lo,j]}·Q_{(j,hi)}`. Since
`|p(i)| < q(i)` (`72k³` against `1.09e16·k³`, comfortably), each product is `< Q`,
so `|T| ≤ count·a(hi)·Q` with `a(k) < 2³¹·k`. Hence `bits(T) < bits(Q) + 2·log₂(hi) + 30`,
i.e. `t_bits = q_bits + 2·log₂(hi) + 32`. The `log₂(hi)` there is only ever used
floored, so it comes from `__builtin_clzll` rather than libm.

The guards (`+64`, `+32`) absorb the `+1` from bit-length and float rounding. The
bounds are only *upper* bounds — if one were ever short, GMP simply reallocates,
so results are never at risk.

> **Caveat.** An earlier verification against exact binary-splitting arithmetic
> (200+ ranges, including narrow high-index ranges where `T > Q`; minimum slack
> ~63 bits) was performed against the **unreduced** leaf and its `6·log₂` constants.
> It has not been repeated since the reduction. The constants above are re-derived
> but not re-measured — correctness is unaffected either way, only the "never
> reallocates" claim.

The same idea sizes the radix conversion's operands: a `d`-digit value has
`≤ d·log₂10` bits, and `3.3219280948873627 ≥ log₂10` keeps the bound safe.

## Precision / limits

- `lo`, `hi`, and the leaf's `6k` are `unsigned long long` (64-bit). Realistic runs
  stay far below any overflow (1 billion digits ≈ 70M terms).
- Memory is the real ceiling, and it is set by the **tree descent**, not the final
  step. `Q` and `T` each run ~2.3× the output length in digits (at 10M digits, `Q`
  is ~22.8M digits ≈ 9.5 MB), and the top `par_depth` levels hold roughly one
  root's worth each — so the peak scales with `par_depth`, and trimming the tail
  cannot lower a high-water mark the tree already set.
