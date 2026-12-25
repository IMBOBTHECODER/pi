# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-file C++ program (`chudnovsky.cpp`) that computes π to N decimal digits with the Chudnovsky series, using GMP integers, binary splitting and OpenMP tasks. `chudnovsky.py` holds the original Python/gmpy2 prototypes and serves as the simple serial reference.

## Environment

- The working copy that builds and runs is **`~/chudnovsky` inside WSL (Ubuntu 26.04)**. `D:\chudnovsky` is a separate clone of the same GitHub repo; the two are synced only through git, so check which one is current before editing.
- The repo **builds and runs under WSL** (Linux g++ with OpenMP). The `main` file in the repo root is the Linux ELF build output (ignored by `.gitignore`'s `*` / `!*.*` rule for extensionless files), not a directory or branch.
- The code has `_WIN32` branches (priority class, sysinfo, peak working set — needs `-lpsapi`), but `build.sh` and the README only cover the Linux/WSL build.
- GMP is expected to be a **locally built, CPU-tuned GMP in `/usr/local`**, not the distro package. Nearly all runtime is inside GMP, so this matters more than compiler flags.

## Commands

Build (run inside WSL):

```sh
sh build.sh               # builds ./main, then prints the ldd line for GMP
#   ldd main | grep gmp     # must show /usr/local/lib, not the distro libgmp
```

- There is **one binary, `main`**. When a static FLINT 3 exists under `$FLINT_DIR` (default `~/opt/flint`), `build.sh` compiles with `-DUSE_FLINT`; otherwise it builds the GMP-only program. With FLINT compiled in, the run uses a **mix** chosen by `choose_engine` from the `MIXES` ladder: 0 FLINT everywhere; 1 FLINT with the root merge done one product at a time; 2 FLINT with the root product on GMP and the top 3 levels' merges one at a time; 3 GMP only — the most FLINT whose `predict_peak_bytes` fits in free RAM plus 1 GiB of swap. Almost all of FLINT's extra memory is three root-sized products in flight, so sequencing them (mix 1) gives 1.75 GiB instead of 2.8 GiB at 100M digits for well under a second, and mix 2 (1.06 GiB, 21–22 s) is below GMP's own peak (1.5 GiB, 29 s); all-GMP is therefore only used for `--mix 3` or a build without FLINT. `--mix N` (0–3) picks any mix by hand; the older `--gmp` and `--flint` flags were removed on 2026-12-06 as duplicates of `--mix 3` and `--mix 0`. The mix is three globals: `g_flint_final` (sqrt, `Q·S`, division), `g_gmp_top` (tree levels from the root kept on GMP, applied as a product-size cap `g_flint_max_limbs` by `set_flint_cap`) and `g_seq_merge` (nodes fewer than this many levels below the root merge one product at a time, releasing each operand at its last use). There is no interactive question any more.
- Any change to the multiply/divide/sqrt paths must be verified with every mix (`--mix 0..3`) and the default, and the GMP-only compile (no `-DUSE_FLINT`) must still build.
- Swap behaviour can be tested at small scale by capping memory: as root, `systemd-run --scope -q -p MemoryMax=1300M -p MemorySwapMax=30G ./main 100M -q --mix 1 --hints` (the program cannot see a cgroup cap, so force `--hints` / `--no-hints` in such tests). **Swap hints** (`g_swap_hints`, `park_mpz` = MADV_PAGEOUT, `fetch_mpz` = MADV_WILLNEED) are switched on by `choose_engine` when the picked mix is predicted not to fit in free RAM. They park a finished child waiting for its sibling, `S`, and — the part that pays — the operands of a one-at-a-time merge that are not yet in use. Alone, with all products running at once, they showed no gain (tested and removed earlier on 2026-12-06); with sequenced merges, all-FLINT at 100M capped to 1300 MiB went from 52/62 s (old behaviour) to 49/34 s (sequenced) to 38/25 s (sequenced + hints) in this program, and 53/39/47 → 58/27/25 → 19/21/20 s in the scratch experiment; 250M capped to 3300 MiB: 182 → 67 → 53 s. Mix 2 at 800 MiB showed no gain from hints (38 vs 40 s, one pair). Swapped timings vary up to 2× run to run. Never run `swapoff -a` in WSL — its swap is not in fstab, so `swapon -a` does not bring it back (`swapon /dev/sdc` did).
- `make tune` for GMP does not work here: `tuneup` aborts ("could not get 4 results within 1.0%") on every core, because under WSL on this hybrid CPU a pinned vCPU still moves between P and E cores. GMP stays on its shipped `x86_64/alderlake` parameters.
- Under WSL, `MemAvailable` is the VM's view and Windows may be unable to back it. A 450M run predicted correctly at 9.5 GiB took 594 s (vs ~153 s for GMP earlier) because the host had ~3 GB free and paged the VM; with other Windows programs closed the same run took ~90 s and 8.4 GiB (reported by the user, 2026-12-06). `.wslconfig` is now `memory=10GB` (lowered from 12 GB at the user's request on 2026-12-07; ~9 GiB free inside WSL), `swap=25GB`, swap file `D:\\wsl-swap-25g.vhdx`. Check Windows' free memory before large runs or benchmarks, and let the user start large runs themselves (they want to be plugged in and to close other programs first).
- **Swap report** (`RunWatch`, `print_swap`, Linux only): its thread samples `VmSwap` from `/proc/self/status` and `SwapTotal - SwapFree` from `/proc/meminfo` every 10 ms, plus getrusage major faults. The sampler must not allocate (both files stay open, `pread` into a static buffer): the fopen version missed a peak by 89 MiB under a cgroup cap because the allocation stalled in reclaim. Verified 2026-12-06 in nine capped runs: within 3 MiB of a 1 ms outside sampler and within 1 MiB of `memory.swap.peak`. `--bench` warns if any step swapped.
- `predict_peak_bytes` is a measured bytes-per-digit table by thread count (in the code comment). Re-measure it if the tree's parallel structure or memory discipline changes. Mixes 1 and 2 were re-measured on 2026-12-06 at 1–16 threads (1 thread at 50M, 2–8 at 100M, 16 at 50M/100M/200M); mix 2 is the least linear (11.4–14.8 B/digit at 16 threads), so its row is scaled from the worst case.
- Memory is held down by two things that are easy to break: `mallopt(M_MMAP_THRESHOLD, 256 KiB)` at the top of `main` (glibc otherwise keeps freed large blocks), and `flint_release_scratch` after every large FLINT operation (fft_small's per-thread buffer only grows). `flint_release_scratch` calls `flint_cleanup()`, so it must never run while an `fmpz` is live on that thread.
- Benchmarking on this machine: it is a 4P+8E laptop CPU and 16 concurrent GMP jobs deliver only ~4× one core, timings drift by 10–20% with heat, and WSL's 14 GB leaves Windows short — a long benchmark run was killed for host memory pressure. Interleave A/B runs, prefer phase timings over end-to-end, and keep runs short.
- With a packaged GMP (`libgmp-dev`), drop the `-I` / `-L` / `-rpath` flags.
- GMP 6.3.0's `configure` fails under GCC 15 unless run with `CC="gcc -std=gnu17"`, and `--build=native` (as the README says) is rejected; plain `./configure` already detects the CPU.
- Use g++. clang++ and icpx were measured ~1.6× slower at 50M digits; single-threaded they match, so the gap is their OpenMP runtime on this task pattern.
- Without `-fopenmp` the program still compiles and is correct, but every `#pragma omp` is ignored and it runs single-threaded.
- Always check the `ldd` line before trusting a benchmark: if the loader falls back to the distro GMP, timings measure the wrong library.

Run:

```sh
./main                    # interactive prompt for the digit count
./main 50M                # k/M/G suffixes and 1e8 forms accepted
./main 1M -o              # also write digits to pi.txt (-o FILE to rename; -p/--print are aliases)
./main 50M -t 8           # cap OpenMP threads
./main 10M -q             # skip the system-info banner
./main 10M --no-progress  # no progress line (drawn only when stderr is a terminal anyway)
./main 1G -b              # write pi.bin: raw integer, 0.415 bytes/digit (-b FILE to rename)
./main --convert pi.bin   # binary file -> decimal pi.txt (-o FILE), no computation
./main 10M -x             # also write pi in base 16 to pi-hex.txt (-x FILE); works with --merge and --convert
./main --bench            # 1-2 min, other programs closed: every mix, a split and its merge, scaling; ends with a BENCH line
python3 planner.py 1G bench-a.txt bench-b.txt [--merge-on 1]   # or the BENCH lines themselves, quoted;   # shares and mixes for Device 1, Device 2, ...; where to merge
./main 1G --part 0-60     # compute 60% of the series -> output/part-0-60.bin
./main --merge part-0-60.bin part-60-100.bin -b   # join parts and finish; digit count comes from the files
python3 readpi.py pi.bin -s 1000 -n 50    # print digits from a binary or text pi file
python3 readpi.py pi.bin                  # curses viewer: scroll, go to position, search, export
```

Output files with a bare name (`pi.txt`, `-o run3.txt`, `-b`) are written to **`output/`** (git-ignored, created on demand; `into_out_dir` in the C++, `in_out_dir` in `readpi.py`); a name with a directory part is used as written, and bare input names fall back to `output/`. Existing digit files live there in both copies.

Flag values are separated or `=`-joined (`-t 8`, `-t=8`); `-t8` is rejected. Each run prints binary-splitting time, output time and peak RSS — these are the numbers used for benchmarking changes. Times print as `2.787 s` / `42.15 s` / `2 min 05.3 s` (`format_secs`) and counts with thousands separators, so scripts that parse them must allow for the space before `s` and the minute form.

Python prototype (optional): `pip install -r requirements.txt`, then `python chudnovsky.py` (reads the digit count from stdin; `__main__` currently times `incremental_chudnovsky` only).

There is no test suite, linter config or CI. Correctness is checked by writing digits with `-o` and comparing against a known-good π digit file or a run of a previous build.

## Architecture (`chudnovsky.cpp`)

The live path is `main` → `bs_chudnovsky` → `bs` (recursive) → `write_pi` → `to_decimal`. `incremental_chudnovsky` (mpf-based, one division per term) is an earlier design kept for reference and is **not called** from `main`.

- **`bs(lo, hi, out, par_depth, need_p)`** — binary splitting over the term range `[lo, hi)`, producing a `Triple (P, Q, T)`. Merge rule: `P = Pl·Pr`, `Q = Ql·Qr`, `T = Tl·Qr + Pl·Tr`.
  - The leaf uses the **reduced** form `p(k) = -(6k-5)(2k-1)(6k-1)`, `q(k) = k³·C3/24` (global `C3_24`), not the textbook `(6k)!/(3k)!` factors. Only the ratio p/q matters, and the reduction roughly halves every operand. The Python `bs_chudnovsky` still uses the unreduced leaf — the two are intentionally different but compute the same rational.
  - `need_p`: a node computes its `P` only if its parent will use it. `T` needs only the left child's `P`, so `need_p` is false along the whole right spine including the root.
  - `par_depth`: the top levels spawn the left subtree as an OpenMP task; below that it is serial. `par_depth = log2(threads) + 2`, capped so no task leaf drops below `MIN_LEAF` terms. This is the single granularity knob and also the main memory/speed dial (each parallel level keeps about one root's worth of triples alive).
  - Near the root (operands ≥ `COMBINE_PAR_BITS`), the four merge multiplies run as parallel tasks.
- **`big_mul`** — the one entry point for large products. When the run's mix allows FLINT for that product (tree products up to `g_flint_max_limbs`; the final `Q·S` if `g_flint_final`), operands of ≥ `FLINT_MUL_LIMBS` go to FLINT's `fft_small`, otherwise `mpz_mul`. FLINT's thread count is thread-local (default 1); `big_mul` sets it around each call from its `threads` argument, which the merge derives from the node's depth below the root (`g_par_depth - par_depth`). The final division uses FLINT's Newton division on read-only borrowed operands. The square root (`flint_isqrt_10005`) uses an `arb` Newton square root on one thread, falling back to `mpz_sqrt` if the floor is not uniquely determined; more threads were measured and do not help because it overlaps the tree.
- **Preallocation** — every `Triple` is `mpz_init2`'d to an upper bound from `p_bits` / `q_bits` / `t_bits` (integral-of-log2 bounds via `log2_antideriv`) so merges never realloc. These are only upper bounds: if one is short GMP reallocates, so a wrong bound costs performance, never correctness. If the leaf formulas change, the per-term constants (`7`, `54`) must be re-derived.
- **`bs_chudnovsky`** — all-integer final step (no `mpf`): works at `digits + GUARD` (16) digits, computes `S = floor(sqrt(10005·10^(2D)))` as a sibling OpenMP task overlapping the tree, trims `Q` and `T` to the working precision + 64 bits (they are ~2.4× longer than needed; this halves the `Q·S` multiply), then `426880·Q·S/T`, then divides the guard digits off. The result is `floor(π·10^digits)` as an `mpz`.
- **Memory discipline** — large operands are released the moment they are consumed. `Triple` owns its fields via its destructor, so consumed fields are shrunk with `Triple::release` (`mpz_realloc2(x, 1)`); calling `mpz_clear` on them would double-free. Peak memory is set by the tree descent, not the final step.
- **`write_pi` / `to_decimal`** — parallel radix conversion: the integer is already "3" followed by n decimals, so it is converted whole at width `n+1` by recursively splitting on precomputed `10^(2^k)` powers, with halves as OpenMP tasks, falling back to `mpz_get_str` below `OUT_BASE` digits.
- **Binary output** — `write_pi_binary` / `read_pi_binary`: 24-byte header (magic `CHUDPI1\n`, digit count, byte count, little-endian u64) then `floor(π·10^n)` least significant byte first. `readpi.py` reads the same format; keep the two in step.
- **Hex output** — `write_pi_hex` (`-x` / `--hex`): from `floor(pi*10^n)`, m = (n·log2(10) − 32)/4 hex digits, q = floor(pi_int·16^m / 10^n) with remainder; if the remainder shows `pi_int+1` could give q+1, trailing digits that the carry could reach are dropped, so every digit is exact. Uses FLINT's division when `g_flint_final`. Verified 2026-12-25 against an independent Machin-formula computation (40,000 hex digits) on mixes 0–3, GMP-only build, `--convert`, `--merge`. `readpi.py` does not read hex files.
- **Split runs** — `--part A-B` (`compute_part`) runs `bs` over the terms from A% to B% (`part_bound`) and writes the node's `(P, Q, T)` to a part file (magic `CHUDPT1\n`, 56-byte header: digits, terms, lo, hi, has-P, elapsed microseconds; then sign + byte count + FNV-1a checksum + magnitude per field). `--merge` (`plan_merge`, `merge_parts`, `merge_pair`) sorts and validates the parts, prints each part's time and the balanced split (the feedback needs no link between machines because the timing travels in the file), joins them left to right one product at a time, runs `compute_S` beside that, and ends in `finish_pi` — the same final step `bs_chudnovsky` uses. `set_flint_cap` always takes the whole series' term count. Verified identical to whole runs at 100 to 100M digits, 2 and 3 parts, mixed mixes/threads/builds. The user asked for this for two machines: this laptop (Windows + WSL, ~10 GiB) and a slower Linux machine with 30 GiB.
- **`--bench` and `planner.py`** — `--bench` (50M digits unless a count is given, 1–2 min) runs a half-size warm-up, every available mix, then the two halves as parts and their merge on mixes first/2/3, resetting the RSS high-water mark between steps (`/proc/self/clear_refs`). It prints and saves (`output/bench-HOSTNAME.txt`) a `BENCH v=3` line: digits, threads, free/total RAM, swap, flint, MHz, avx2/avx512, memory bandwidth, `half`/`halfm`, `tN`/`mN` (whole run per mix), `pa`/`pam`/`pb`/`pbm` (parts), `gN`/`gNm` (merge per mix). `planner.py` reads those lines or files (v1–v3), calls the machines Device 1, 2, …, and balances shares so parts finish together under each machine's RAM (`--merge-on N` picks the merge device; it chooses the fastest merge mix that fits). Its model, fitted 2026-12-06 on a quiet machine: a part costs `part_cost` × a whole run of the part's own size (not proportional to share; measured per machine as `pa/half`, `pb/half`; GMP parts ×0.80); time ~ digits^e with e the average of the machine's half→full reading and 1.17; part memory = whole-run memory at the part's size × 1.40 on mix 0 when it carries P (else ~1.05–1.15); merge time and memory per mix from `gN`. Memory figures are max(measured, table) because peaks vary run to run. Validation on this laptop (bench at 50M predicting 20 runs at 25M–200M): time −7%…+14%, mean abs 5%; memory never under, +4%…+66% over. Not yet checked across two machines. A part now uses its own root size for the GMP/FLINT cap (`set_flint_cap(root_bits)`), so a part behaves like a whole run of its size on the same mix. Keep the BENCH fields and the planner's tables in step with the C++. Benchmarks must be run with other programs closed; the user closes them and then lets Claude run short ones (≤200M digits).
- **Reporting** — `print_sysinfo`, `peak_rss_mb` (sampled once after binary splitting and once after output so the two phases can be told apart), `format_secs` / `format_mem` / `fmt_count` / `fmt_pct`. Labels share an 18-column first field.
- **Progress line** — `RunWatch` (a local in `main`) runs one thread: swap sampling every 10 ms and a redraw of the progress line every 250 ms on stderr, only if stderr is a tty and `--no-progress` was not given. Phases are named with `progress_phase`; the tree's work is counted by `progress_node` in the `bs` wrapper around `bs_node` (post-order) and in `to_decimal` (after each division), weight `c·log2(c)^4`, fitted 2026-12-07 so the bar tracks the clock (log² ran far ahead). Anything printed while a phase is set must go through `say()` or call `progress_done()` first, or it lands on the progress line. `--bench` shows the line too.

Tuning constants live next to their use: `MIN_LEAF`, `COMBINE_PAR_BITS`, `OUT_BASE`, `OUT_PAR`, `GUARD`.

## Documentation

- The README refers to a separate `DESIGN.md`, and code comments cite it by section name ("Preallocation bounds", "All-integer final step", "Parallel base-10 conversion"). That file does not currently exist — its content is appended to the bottom of `README.md` under a second `# Design` heading. Look there for the derivations, measured numbers and the caveat that the preallocation bounds have not been re-measured since the leaf reduction.
- Comments in the code record measured results and rejected experiments (e.g. `M_ARENA_MAX` in `main`). Keep that style when changing performance-sensitive code: state what was measured and why a choice was made.

## Host-specific scripts

`reclaim-swap.ps1` (only in `D:\chudnovsky`) deletes WSL's swap vhdx to recover disk space after a large run that swapped. It is git-ignored, reads the swap path from the `swapFile=` line of this machine's `.wslconfig`, and **shuts down WSL** (killing any running computation) — do not run it without being asked.
