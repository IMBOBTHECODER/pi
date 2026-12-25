// Copyright (C) 2026  Pham Tien Dat

#include <gmp.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

// Optional: route large multiplies, the final division and the square root
// through FLINT 3's fft_small (build with -DUSE_FLINT, see build.sh). FLINT is
// ~1.7x faster but needs ~3x the memory, so it is chosen per run, only when
// the predicted peak fits in RAM (see choose_engine). Without USE_FLINT
// everything stays on GMP.
#ifdef USE_FLINT
#include <flint/flint.h>
#include <flint/mpn_extras.h>
#include <flint/fmpz.h>
#include <flint/arb.h>
#endif

// for the process scheduling priority and the system info banner (see main)
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>          // peak working set -- link with -lpsapi
#include <direct.h>         // _mkdir
#else
#include <sys/resource.h>
#include <sys/stat.h>       // mkdir
#include <unistd.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>         // mallopt
#endif
#ifdef __linux__
#include <sys/mman.h>       // madvise, mlock
#include <fcntl.h>          // open (swap watcher)
#endif
#include <atomic>
#include <cstdarg>
#include <thread>             // run watcher: progress line and swap sampling
#include <mutex>
#include <condition_variable>
#ifdef _WIN32
#include <io.h>               // _isatty
#endif

// 640320^3 / 24 (exact) -- the reduced leaf denominator, see bs
static mpz_t C3_24;

struct Triple {
    mpz_t P, Q, T;
    // Preallocate P, Q, T each to their own size (see p_bits/q_bits/t_bits) so the
    // merge multiplies that fill them never realloc. Default 1 = GMP's minimum.
    explicit Triple(mp_bitcnt_t pb = 1, mp_bitcnt_t qb = 1, mp_bitcnt_t tb = 1) {
        mpz_init2(P, pb);
        mpz_init2(Q, qb);
        mpz_init2(T, tb);
    }
    ~Triple() { mpz_clears(P, Q, T, NULL); }
    // Hand back a field's storage once it's been consumed. Can't mpz_clear it --
    // the destructor still owns it -- so shrink to GMP's minimum instead, which
    // frees the limbs and leaves a valid (zeroed) mpz behind.
    static void release(mpz_t x) { mpz_realloc2(x, 1); }
    // prevent accidental copies (they'd double-clear)
    Triple(const Triple&) = delete;
    Triple& operator=(const Triple&) = delete;
};

// ---- Swap hints -----------------------------------------------------------
// When a run is not expected to fit in RAM (choose_engine decides), tell the
// kernel which big operands are idle ("park": MADV_PAGEOUT, so they go to swap
// ahead of pages still in use) and which are about to be read ("fetch":
// MADV_WILLNEED, one read-ahead sweep instead of a fault per page).
//
// On their own, with every merge product running at once, these did nothing
// measurable: nothing sits idle long enough. They pay together with
// one-at-a-time merges (g_seq_merge), where the operands of the products not
// yet running are idle for seconds. Measured with memory capped by a cgroup,
// all FLINT, 16 threads, on a scratch build:
//     100M digits, cap 1300 MiB (3 rounds)      250M digits, cap 3300 MiB
//     all at once            53, 39, 47 s        181.5 s
//     one at a time          58, 27, 25 s         67.4 s
//     one at a time + hints  19.4, 20.6, 20.4 s   52.8 s
// against 15 s for 100M with no cap. Off when the run fits: paging out memory
// that would have stayed in RAM only costs time.
static bool g_swap_hints = false;
static const size_t HINT_MIN_BYTES = 8u << 20;      // not worth a syscall below this

#if defined(__linux__) && defined(MADV_PAGEOUT)
static void hint_mpz(const mpz_t x, int advice)
{
    size_t bytes = mpz_size(x) * sizeof(mp_limb_t);
    if (bytes < HINT_MIN_BYTES) return;
    uintptr_t a = (uintptr_t)mpz_limbs_read(x), b = a + bytes;
    a = (a + 4095) & ~(uintptr_t)4095;              // whole pages inside the limbs
    b &= ~(uintptr_t)4095;
    if (b > a) madvise((void *)a, b - a, advice);   // a hint: failure is harmless
}
static void park_mpz(const mpz_t x)  { if (g_swap_hints) hint_mpz(x, MADV_PAGEOUT); }
static void fetch_mpz(const mpz_t x) { if (g_swap_hints) hint_mpz(x, MADV_WILLNEED); }
#else
static void park_mpz(const mpz_t)  {}
static void fetch_mpz(const mpz_t) {}
#endif
static void park(const Triple &t)  { park_mpz(t.P);  park_mpz(t.Q);  park_mpz(t.T); }
static void fetch(const Triple &t) { fetch_mpz(t.P); fetch_mpz(t.Q); fetch_mpz(t.T); }

// ---- Large multiply -------------------------------------------------------
// big_mul(r, a, b, threads): r = a * b, r must not alias a or b.
//
// With USE_FLINT, operands of at least FLINT_MUL_LIMBS limbs go to FLINT's
// fft_small instead of GMP's Schoenhage-Strassen. Measured on an i5-13500H
// against a raptorlake-tuned GMP 6.3.0, equal-size operands, one thread:
// 0.8x at 1k limbs, 1.3x at 2k, 1.7x at 8k, 2.5x at 500k, 3.1x at 16M limbs --
// so the cutoff sits where FLINT starts winning. Below it, and without
// USE_FLINT, this is mpz_mul.
//
// `threads` is how many threads FLINT may use for this one product. FLINT's
// thread count is thread-local and defaults to 1, so it is set around the call
// and put back: a product inside a busy parallel subtree must stay on its own
// core, and only the few merges near the root (where cores are idle) get more.
// fft_small itself never uses more than 8.
static int g_threads = 1;      // total threads available (OpenMP's max)
// How much of the run FLINT gets; set once in main by choose_engine. The mix
// is a dial because FLINT's extra memory peaks in the big products near the
// root, while most of its speed comes from everywhere else:
//   g_flint_final  the square root, Q*S and the division. They run one at a
//                  time after (or beside) the tree, so they cost little memory.
//   g_gmp_top      how many levels of the tree, counted from the root, keep
//                  their products on GMP. 0 = FLINT everywhere, GMP_WHOLE_TREE
//                  = no FLINT in the tree at all.
static const int GMP_WHOLE_TREE = 1000;
static bool g_flint_final = false;
static int  g_gmp_top = GMP_WHOLE_TREE;
// Nodes fewer than this many levels below the root do their merge one product
// at a time instead of all at once (see the merge in bs). Part of the mix.
static int  g_seq_merge = 0;
static int  g_mix_index = 0;       // which row of MIXES this run uses (for --bench)
// Products of more than this many limbs stay on GMP: g_gmp_top turned into a
// size, by bs_chudnovsky, since a node knows its operands but not its depth.
static mp_size_t g_flint_max_limbs = 0;
#ifdef USE_FLINT
static const mp_size_t FLINT_MUL_LIMBS = 2048;
#endif
#ifdef USE_FLINT
// Give this thread's FLINT scratch back to the system after a large operation.
//
// fft_small keeps one context per thread, and its scratch buffer and tables
// only ever grow: once a thread has done one huge product it holds that
// product's buffer for the rest of the run. OpenMP moves the big merges across
// all the threads, so every thread ends up sitting on a root-sized buffer --
// that, not the FFTs in flight, was most of FLINT's memory.
// Measured at 100M digits on 16 threads: 7.0 GiB peak without this, 3.5 GiB
// with it, and no difference in time (a limit of 2048, 131072 or 2097152
// limbs all land within noise; the lower two save the most).
// flint_cleanup() drops the calling thread's caches (the context is rebuilt on
// the next product), so it is only called after operations big enough that
// the rebuild is noise, and never while an fmpz is live on this thread.
static const mp_size_t FLINT_RELEASE_LIMBS = 1 << 17;       // product size, in limbs
static void flint_release_scratch(mp_size_t product_limbs)
{
    if (product_limbs >= FLINT_RELEASE_LIMBS) flint_cleanup();
}
#endif

static void big_mul(mpz_t r, const mpz_t a, const mpz_t b, int threads = 1, bool final_step = false)
{
#ifdef USE_FLINT
    mp_size_t an = mpz_size(a), bn = mpz_size(b);
    bool flint = final_step ? g_flint_final : (an + bn <= g_flint_max_limbs);
    if (flint && (an < bn ? an : bn) >= FLINT_MUL_LIMBS) {
        bool neg = (mpz_sgn(a) < 0) != (mpz_sgn(b) < 0);
        mp_ptr rp = mpz_limbs_write(r, an + bn);
        _flint_set_num_workers(threads - 1);
        if (an >= bn)       // flint_mpn_mul wants the longer operand first
            flint_mpn_mul(rp, mpz_limbs_read(a), an, mpz_limbs_read(b), bn);
        else
            flint_mpn_mul(rp, mpz_limbs_read(b), bn, mpz_limbs_read(a), an);
        _flint_set_num_workers(0);
        flint_release_scratch(an + bn);
        mpz_limbs_finish(r, neg ? -(an + bn) : (an + bn));   // also normalises
        return;
    }
#else
    (void)threads; (void)final_step;
#endif
    mpz_mul(r, a, b);
}

// 3nd design (C++, Incremental + GMP)
//
// Uses the ratio between consecutive terms to compute each term from the previous one
//
// `result` must already be initialized with enough precision (see main).
// n: number of digits
void incremental_chudnovsky(mpf_t result, unsigned long n)
{
    mp_bitcnt_t prec = mpf_get_prec(result);
    unsigned long term = (n + 13) / 14; // ceil(n / 14)

    // 640320^3. Local: bs uses the reduced C3/24, so this design is its only user.
    mpz_t C3;
    mpz_init(C3);
    mpz_ui_pow_ui(C3, 640320, 3);

    mpz_t AkB;
    mpz_init_set_ui(AkB, 13591409);

    // Per-iteration integer factors stay small (~60 digits), so build them
    // exactly in mpz and apply them to the big floats with one mpf_mul each.
    mpz_t num_k, den_k;
    mpz_init(num_k);
    mpz_init(den_k);

    // Track the term value itself instead of a separate numerator and
    // denominator: t_k = t_{k-1} * num_k / den_k. Both num_k and den_k are
    // small, so each iteration is O(precision) — no big/big division.
    mpf_t t, pi, tmp;
    mpf_init2(t, prec);
    mpf_init2(pi, prec);
    mpf_init2(tmp, prec);

    // t = 13591409 / sqrt(262537412640768000)
    mpf_set_z(tmp, C3);
    mpf_sqrt(tmp, tmp);
    mpf_set_ui(t, 13591409);
    mpf_div(t, t, tmp);

    mpf_set(pi, t);

    for (unsigned long k = 1; k <= term; ++k) {
        unsigned long K6 = 6 * k;
        unsigned long K3 = 3 * k;

        // denominator factor uses the previous AkB (AkB - 545140134 in Python)
        mpz_set_ui(den_k, K3);
        mpz_mul_ui(den_k, den_k, K3 - 1);
        mpz_mul_ui(den_k, den_k, K3 - 2);
        mpz_mul_ui(den_k, den_k, k);
        mpz_mul_ui(den_k, den_k, k);
        mpz_mul_ui(den_k, den_k, k);
        mpz_mul(den_k, den_k, C3);
        mpz_mul(den_k, den_k, AkB);

        mpz_add_ui(AkB, AkB, 545140134);

        mpz_set_ui(num_k, K6);
        mpz_mul_ui(num_k, num_k, K6 - 1);
        mpz_mul_ui(num_k, num_k, K6 - 2);
        mpz_mul_ui(num_k, num_k, K6 - 3);
        mpz_mul_ui(num_k, num_k, K6 - 4);
        mpz_mul_ui(num_k, num_k, K6 - 5);
        mpz_mul(num_k, num_k, AkB);

        mpf_neg(t, t);
        mpf_set_z(tmp, num_k);
        mpf_mul(t, t, tmp);
        mpf_set_z(tmp, den_k);
        mpf_div(t, t, tmp);

        mpf_add(pi, pi, t);
    }

    // result = 1 / (12 * pi)
    mpf_mul_ui(pi, pi, 12);
    mpf_ui_div(result, 1, pi);

    mpz_clear(C3);
    mpz_clear(AkB);
    mpz_clear(num_k);
    mpz_clear(den_k);
    mpf_clear(t);
    mpf_clear(pi);
    mpf_clear(tmp);
}

// Upper bounds (bits) on P, Q, T for a term range, so a Triple can be
// preallocated and its merge multiplies never realloc. Derivation in DESIGN.md
// ("Preallocation bounds").

// Antiderivative of log2: F(x) = x*log2(x) - x/ln2  (1/ln2 = 1.4426950408889634),
// clamped at x = 1 since term 0 is trivial and log2(0) is undefined. One log2 call,
// so a node sharing an endpoint between two ranges evaluates it once (see bs).
static double log2_antideriv(unsigned long long v)
{
    double x = (v < 1) ? 1.0 : (double)v;
    return x * log2(x) - x * 1.4426950408889634;
}
// integral of log2 over [lo, hi)
static double log2_integral(unsigned long long lo, unsigned long long hi)
{
    return log2_antideriv(hi) - log2_antideriv(lo);
}
// base = 3 * log2_integral(lo, hi), count = hi - lo. Passing the precomputed base
// means the integral (two log2 calls) is done once per range, not once per field.
static mp_bitcnt_t p_bits(double base, unsigned long long count)
{
    return (mp_bitcnt_t)(base + 7.0 * (double)count) + 64;
}
static mp_bitcnt_t q_bits(double base, unsigned long long count)
{
    return (mp_bitcnt_t)(base + 54.0 * (double)count) + 64;
}
static mp_bitcnt_t t_bits(double base, unsigned long long count, unsigned long long hi)
{
    // floor(log2(hi)) via clz, not libm: hi >= 1 here, so clzll is well-defined.
    return q_bits(base, count) + 2 * (mp_bitcnt_t)(63 - __builtin_clzll(hi)) + 32;
}

// Below this many terms a subtree stops spawning tasks. On a balanced tree this
// leaf-size floor equals a depth limit, so it's folded into par_depth below.
static const unsigned long MIN_LEAF = 2048;

// Merge multiplies run as parallel tasks only when operands reach this many bits
// (near the root, where cores are free); smaller nodes merge serially. ~39k digits.
static const size_t COMBINE_PAR_BITS = 1u << 17;

// par_depth at the root, so a node can tell how far below the root it is (see
// the merge in bs). Set once by bs_chudnovsky before the tree starts.
static int g_par_depth = 0;

// Binary-splitting core: (P, Q, T) for the term range [lo, hi). The leaf uses the
// reduced p/q -- the raw (6k)!/(3k)!(k!)^3 form shares a factor of 8(3k)(3k-1)(3k-2)
// between P and Q that cancels in T/Q; dropping it halves every operand. Merge rule:
//     P = left.P * right.P
//     Q = left.Q * right.Q
//     T = left.T * right.Q + left.P * right.T
// Subtrees are independent, so they run as OpenMP tasks. need_p: a node builds
// its P only if the parent uses it (the right spine, incl. the root, doesn't).
// See DESIGN.md for the algorithm and optimisations.
// ---- Progress ----------------------------------------------------------------
// A rough figure for the progress line that RunWatch draws on stderr, when it
// is a terminal. The work in a subtree of c terms is modelled as
// W(c) = c log2(c)^4. A node of PROGRESS_MIN terms or more adds its subtree's
// W when it finishes, minus what its children already added; the sum reaches
// W(root) exactly at the end, and the millions of small nodes cost nothing.
// The power is fitted, not derived: a multiply of c terms costs about c log c,
// which would give log^2, but the top levels are slower than that (bigger
// terms, fewer tasks to share the cores), and log^2 ran far ahead of the
// clock. Measured 2026-12-07 at 100M on mixes 0, 1 and 3 and at 200M on mix 2,
// the percentage shown at 25 / 50 / 75% of the "binary splitting" time
// (which includes the final step) was: log^2 38-48 / 68-77 / 87-91,
// log^3 27-40 / 53-71 / 79-87, log^4 20-27 / 45-61 / 76-84.
// The decimal conversion splits the same way and uses the same accounting,
// but counts each node when its division is done, since there the work is
// at the top of the tree, before the halves.
static const unsigned long long PROGRESS_MIN = 4096;
static std::atomic<unsigned long long> g_prog_done{0};
static std::atomic<unsigned long long> g_prog_total{0};
static std::mutex g_prog_mu;            // guards everything below
static char g_phase[48] = "";           // empty: nothing to draw
static bool g_phase_fraction = false;   // the phase reports g_prog_done / g_prog_total
static std::chrono::steady_clock::time_point g_phase_t0;
static bool g_progress_on = false;      // stderr is a terminal and --no-progress not given
static int g_prog_drawn = 0;            // length of the line now on screen

static double progress_weight(unsigned long long c)
{
    double l = log2((double)c + 1.0);
    return (double)c * l * l * l * l;
}

// The next fraction-reporting phase covers a tree of `count` terms (or digits).
static void progress_start(unsigned long long count)
{
    g_prog_done = 0;
    g_prog_total = (unsigned long long)progress_weight(count);
}

// A node of `count` whose children had cl and cr has finished.
static inline void progress_node(unsigned long long count, unsigned long long cl, unsigned long long cr)
{
    if (count < PROGRESS_MIN) return;
    double w = progress_weight(count);
    if (cl >= PROGRESS_MIN) w -= progress_weight(cl);
    if (cr >= PROGRESS_MIN) w -= progress_weight(cr);
    if (w > 0.0) g_prog_done += (unsigned long long)w;
}

static void progress_clear_locked(void)
{
    if (g_prog_drawn > 0) fprintf(stderr, "\r%*s\r", g_prog_drawn, "");
    g_prog_drawn = 0;
}

// Name what the run is doing now. with_fraction: show a bar from
// progress_node's work (call progress_start first).
static void progress_phase(const char *name, bool with_fraction = false)
{
    std::lock_guard<std::mutex> lk(g_prog_mu);
    snprintf(g_phase, sizeof g_phase, "%s", name);
    g_phase_fraction = with_fraction;
    g_phase_t0 = std::chrono::steady_clock::now();
}

// Stop drawing and wipe the line, so a result can be printed in its place.
static void progress_done(void)
{
    std::lock_guard<std::mutex> lk(g_prog_mu);
    g_phase[0] = '\0';
    progress_clear_locked();
}

// printf for result lines: wipes the progress line first.
static void say(const char *fmt, ...)
{
    progress_done();
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

static void format_secs_short(char *buf, size_t n, double s)
{
    if (s < 60.0)        snprintf(buf, n, "%.1f s", s);
    else if (s < 3600.0) snprintf(buf, n, "%d min %02d s", (int)s / 60, (int)s % 60);
    else                 snprintf(buf, n, "%d h %02d min", (int)s / 3600, (int)s / 60 % 60);
}

// Called by RunWatch's thread. swap_mib: this process's memory in swap now.
static void progress_draw(double swap_mib)
{
    std::lock_guard<std::mutex> lk(g_prog_mu);
    if (!g_progress_on || g_phase[0] == '\0') return;
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_phase_t0).count();
    if (el < 0.3) return;                          // short phases: don't flash
    char line[160], t[32];
    format_secs_short(t, sizeof t, el);
    int len;
    unsigned long long total = g_prog_total.load();
    if (g_phase_fraction && total > 0) {
        double f = (double)g_prog_done.load() / (double)total;
        if (f > 0.99) f = 0.99;                    // 100% is the result line
        const int W = 20;
        char bar[W + 1];
        int filled = (int)(f * W);
        for (int i = 0; i < W; ++i) bar[i] = i < filled ? '#' : '.';
        bar[W] = '\0';
        len = snprintf(line, sizeof line, "  %-18s [%s] %3d%%  %s", g_phase, bar, (int)(f * 100.0), t);
    } else {
        len = snprintf(line, sizeof line, "  %-18s %s", g_phase, t);
    }
    if (swap_mib >= 1.0 && len < (int)sizeof line - 32)
        len += snprintf(line + len, sizeof line - len, swap_mib < 1024.0 ? "  swap %.0f MiB" : "  swap %.1f GiB",
                        swap_mib < 1024.0 ? swap_mib : swap_mib / 1024.0);
    fprintf(stderr, "\r%s", line);
    if (g_prog_drawn > len) fprintf(stderr, "%*s", g_prog_drawn - len, "");
    g_prog_drawn = len > g_prog_drawn ? len : g_prog_drawn;
    fflush(stderr);
}

void bs(unsigned long long lo, unsigned long long hi, Triple& out, int par_depth, bool need_p = false);

// One node of the tree; bs (below) wraps it to count progress.
static void bs_node(unsigned long long lo, unsigned long long hi, Triple& out, int par_depth, bool need_p)
{
    unsigned long long count = hi - lo;

    if (count == 1) {
        // one term, with index `lo`
        if (lo == 0) {
            mpz_set_ui(out.P, 1);
            mpz_set_ui(out.Q, 1);
        } else {
            unsigned long long k6 = 6 * lo;

            // P = -(6k-5)(2k-1)(6k-1),  k = lo
            mpz_set_ui(out.P, k6 - 5);
            mpz_mul_ui(out.P, out.P, 2 * lo - 1);
            mpz_mul_ui(out.P, out.P, k6 - 1);
            mpz_neg(out.P, out.P);

            // Q = k^3 * C3/24
            mpz_set_ui(out.Q, lo);
            mpz_mul_ui(out.Q, out.Q, lo);
            mpz_mul_ui(out.Q, out.Q, lo);
            mpz_mul(out.Q, out.Q, C3_24);
        }

        // T = (545140134*lo + 13591409) * P   (linear factor fits in <96 bits)
        mpz_t ak;
        mpz_init2(ak, 80);
        mpz_set_ui(ak, 545140134UL);
        mpz_mul_ui(ak, ak, lo);
        mpz_add_ui(ak, ak, 13591409UL);
        mpz_mul(out.T, ak, out.P);
        mpz_clear(ak);
        return;
    }

    unsigned long long mid = (lo + hi) / 2;
    unsigned long long cL = mid - lo, cR = hi - mid;
    // The two child ranges meet at mid, so F(mid) serves both: 3 log2 calls, not 4.
    double fLo = log2_antideriv(lo), fMid = log2_antideriv(mid), fHi = log2_antideriv(hi);
    double baseL = 3.0 * (fMid - fLo), baseR = 3.0 * (fHi - fMid);
    Triple left (p_bits(baseL, cL), q_bits(baseL, cL), t_bits(baseL, cL, mid)),
           right(p_bits(baseR, cR), q_bits(baseR, cR), t_bits(baseR, cR, hi));

    // Left child's P always feeds our T; the right child's P is needed only if
    // ours is. Spawn the left subtree as a task, keep the right on this thread.
    if (par_depth > 0) {
        // Swap hints: whichever child finishes first has nothing to do until
        // its sibling is done, so its result is parked, and both are fetched
        // back for the merge. No-ops unless g_swap_hints.
        std::atomic<bool> left_done(false), right_done(false);

        #pragma omp task shared(left, left_done, right_done)   // non-copyable -> share
        {
            bs(lo, mid, left, par_depth - 1, true);
            left_done = true;
            if (!right_done) park(left);
        }

        bs(mid, hi, right, par_depth - 1, need_p);
        right_done = true;
        if (!left_done) park(right);

        #pragma omp taskwait
        fetch(left);
        fetch(right);
    } else {
        bs(lo, mid, left, 0, true);
        bs(mid, hi, right, 0, need_p);
    }

    // Merge. The four products are independent (distinct outputs, read-only
    // inputs), so near the root run them as parallel tasks.
#ifdef _OPENMP
    if (mpz_sizeinbase(left.Q, 2) >= COMBINE_PAR_BITS) {
        mpz_t t_left, t_right;             // the two halves of T
        mpz_init2(t_left,  t_bits(baseL, cL, mid) + q_bits(baseR, cR));   // = left.T * right.Q
        mpz_init2(t_right, p_bits(baseL, cL) + t_bits(baseR, cR, hi));    // = left.P * right.T

        // Threads each product may use inside FLINT (ignored on plain GMP). A
        // level `depth` below the root has 2^depth nodes merging at about the
        // same time, each with 3 or 4 products, so split the cores evenly
        // between them; below the task levels every core is already busy.
        int mt = 1;
        bool one_at_a_time = false;
        if (par_depth > 0) {
            int depth = g_par_depth - par_depth;
            one_at_a_time = depth < g_seq_merge;
            mt = g_threads / ((one_at_a_time ? 1 : (need_p ? 4 : 3)) << depth);
            if (mt < 1) mt = 1;
        }

        if (one_at_a_time) {
            // One product at a time, each with the whole of this node's share
            // of the cores, releasing every operand at its last use. Three or
            // four root-sized products in flight at once are what sets FLINT's
            // peak, and on FLINT a product alone on all cores is about as fast
            // as three sharing them. Measured at 100M digits, 16 threads, all
            // FLINT, root only (scratch build, operands not yet released
            // early): 2952 -> 1780 MiB for 15.0 -> 15.4 s. On GMP a product is
            // single-threaded, so there this trades time for memory.
            // With swap hints on, operands are parked until their product runs.
            park_mpz(left.P); park_mpz(left.Q); park_mpz(right.T); park_mpz(right.P);
            big_mul(t_left, left.T, right.Q, mt);
            Triple::release(left.T);
            park_mpz(t_left);
            fetch_mpz(left.Q);
            big_mul(out.Q, left.Q, right.Q, mt);
            Triple::release(left.Q);
            Triple::release(right.Q);
            park_mpz(out.Q);                   // fetched by whoever reads it next
            fetch_mpz(left.P); fetch_mpz(right.T);
            big_mul(t_right, left.P, right.T, mt);
            Triple::release(right.T);
            if (need_p) {
                fetch_mpz(right.P);
                big_mul(out.P, left.P, right.P, mt);
            }
            Triple::release(left.P);
            Triple::release(right.P);
            fetch_mpz(t_left);
            mpz_add(t_left, t_left, t_right);  // in place: no third root-sized T
            mpz_clear(t_right);
            mpz_swap(out.T, t_left);
            mpz_clear(t_left);
            return;
        }

        if (need_p) {
            #pragma omp task shared(out, left, right)
            big_mul(out.P, left.P, right.P, mt);
        }
        #pragma omp task shared(out, left, right)
        big_mul(out.Q, left.Q, right.Q, mt);
        #pragma omp task shared(t_left, left, right)
        big_mul(t_left, left.T, right.Q, mt);
        #pragma omp task shared(t_right, left, right)
        big_mul(t_right, left.P, right.T, mt);
        #pragma omp taskwait

        mpz_add(out.T, t_left, t_right);   // T = left.T*right.Q + left.P*right.T
        mpz_clear(t_left);
        mpz_clear(t_right);
        return;
    }
#endif

    // Serial merge (small node, or no OpenMP).
    if (need_p)
        mpz_mul(out.P, left.P, right.P);
    mpz_mul(out.Q, left.Q, right.Q);
    mpz_mul(out.T, left.T, right.Q);
    mpz_addmul(out.T, left.P, right.T);    // T += left.P * right.T
}

void bs(unsigned long long lo, unsigned long long hi, Triple& out, int par_depth, bool need_p)
{
    bs_node(lo, hi, out, par_depth, need_p);
    unsigned long long mid = (lo + hi) / 2;
    progress_node(hi - lo, mid - lo, hi - mid);
}

// S = floor(sqrt(10005 * 10^(2D))) through FLINT: sqrt(10005) as a ball by
// Newton iteration on fft_small, scaled by an exact 10^D, then floored. The
// floor is accepted only if the ball pins down a single integer (64 spare bits
// make a miss a ~2^-64 event); otherwise returns false and the caller falls
// back to mpz_sqrt, so S is always the exact floor and digits never change.
// Measured at 50M digits, one thread, nothing else running: 0.9 s against
// 2.5 s for mpz_ui_pow_ui + mpz_sqrt. It stays on one thread because it runs
// beside the tree, which already has every core.
static bool flint_isqrt_10005(mpz_t S, unsigned long D)
{
#ifdef USE_FLINT
    if (!g_flint_final || D < 20000) return false;  // GMP run, or too small to matter
    slong prec = (slong)((double)D * 3.3219280948873627) + 14 + 64;
    arb_t s, pw;
    fmpz_t f;
    arb_init(s); arb_init(pw); fmpz_init(f);
    arb_sqrt_ui(s, 10005, prec);
    arb_set_ui(pw, 5);
    arb_pow_ui(pw, pw, D, ARF_PREC_EXACT);        // 5^D, exact
    arb_mul_2exp_si(pw, pw, (slong)D);            // 10^D
    arb_mul(s, s, pw, prec + 64);
    arb_clear(pw);
    arb_floor(s, s, prec + 64);
    bool ok = arb_get_unique_fmpz(f, s);
    arb_clear(s);
    if (ok) fmpz_get_mpz(S, f);
    fmpz_clear(f);
    flint_release_scratch(prec / 32);       // after the last fmpz is gone
    return ok;
#else
    (void)S; (void)D;
    return false;
#endif
}

static const unsigned long GUARD = 16;            // guard digits absorb the floors

// Terms of the series needed for D digits (~14.18 digits per term).
static unsigned long series_terms(unsigned long D)
{
    return (unsigned long)(D / 14.1816474627254776555) + 1;
}

// Task depth for a tree over `count` terms: spawn tasks for the top levels only
// (~4 tasks/core is plenty on a balanced tree), but not so deep that a leaf
// falls below MIN_LEAF terms. Also records it in g_par_depth.
static int tree_par_depth(unsigned long long count)
{
    int par_depth = 0;
#ifdef _OPENMP
    for (int nt = omp_get_max_threads(); (1 << par_depth) < nt; ++par_depth) {}
    par_depth += 2;
#endif
    int max_depth = 0;
    while ((count >> (max_depth + 1)) >= MIN_LEAF) ++max_depth;
    if (par_depth > max_depth) par_depth = max_depth;
    g_par_depth = par_depth;
    return par_depth;
}

// The root's products are about root_limbs long and each level down halves
// them, so "the top g_gmp_top levels stay on GMP" is a cap midway (x1.4)
// between the last GMP level's size and the first FLINT level's. `root_bits`
// is the size of the root of the tree being run: the whole series for a whole
// run and for --merge, the part's own root for --part. A part therefore
// behaves like a whole run of its own size under the same mix, which is what
// lets --bench's whole-run figures predict it (measured before this, at 100M:
// a 50% part on mix 2 peaked at 895 MiB, mix 1's figure, not mix 2's).
static void set_flint_cap(double root_bits)
{
    double root_limbs = root_bits / 64.0;
    if (g_gmp_top <= 0)                  g_flint_max_limbs = ((mp_size_t)1 << 62);
    else if (g_gmp_top >= 60)            g_flint_max_limbs = 0;
    else g_flint_max_limbs = (mp_size_t)(root_limbs * 1.4 / (double)(1ULL << g_gmp_top));
}

// S = floor(sqrt(10005 * 10^(2D))).
static void compute_S(mpz_t S, unsigned long D)
{
    // Built in place: a separate 10^(2D) would sit allocated at ~2D digits
    // (~290 MB at 350M) for the whole tree, unread. sqrt then shrinks the
    // value to D digits but not the allocation, so hand that half back too
    // -- this is the peak, and it is concurrent with the tree.
    if (!flint_isqrt_10005(S, D)) {
        mpz_ui_pow_ui(S, 10, 2 * D);  // 10^(2D)
        mpz_mul_ui(S, S, 10005);
        mpz_sqrt(S, S);
        mpz_realloc2(S, (mp_bitcnt_t)((double)D * 3.3219280948873627) + 64);
    }
    park_mpz(S);                      // not read again until the tree is done
}

static void finish_pi(mpz_t result, Triple &sum, mpz_t S, unsigned long D);

// Chudnovsky via binary splitting. All-integer final step: work at D digits and
// scale by 10^D, so S = floor(sqrt(10005*10^(2D))) and pi*10^D ~ 426880*Q*S/T.
// `result` receives floor(pi * 10^digits). See DESIGN.md ("All-integer final step").
void bs_chudnovsky(mpz_t result, unsigned long digits)
{
    unsigned long D = digits + GUARD;             // working precision, in digits
    unsigned long terms = series_terms(D);
    int par_depth = tree_par_depth(terms);

    mpz_t S;
    mpz_init(S);

    double base = 3.0 * log2_integral(0, terms);
    Triple sum(p_bits(base, terms), q_bits(base, terms), t_bits(base, terms, terms));
    set_flint_cap((double)t_bits(base, terms, terms));
    progress_start(terms);
    progress_phase("binary splitting", true);

#ifdef _OPENMP
    #pragma omp parallel
    #pragma omp single nowait
#endif
    {
        // S depends only on the precision, not on the series, so run it as a
        // sibling task that overlaps the tree instead of adding to the tail.
#ifdef _OPENMP
        #pragma omp task shared(S)
#endif
        compute_S(S, D);

        bs(0, terms, sum, par_depth);   // root P is unused (need_p defaults false)
        progress_phase("square root");  // shown only if it is still running

#ifdef _OPENMP
        #pragma omp taskwait                          // also waits for the S task
#endif
    }
    finish_pi(result, sum, S, D);
}

// The final step: pi from the root's Q and T and the square root S. Consumes
// all three (S is cleared).
static void finish_pi(mpz_t result, Triple &sum, mpz_t S, unsigned long D)
{
    fetch_mpz(sum.Q); fetch_mpz(sum.T); fetch_mpz(S);     // may have been parked
    // result = 426880 * Q * S / T  ~ pi * 10^D. Q, S and T are each ~n digits or
    // more and are dead the moment they're consumed, so release the storage before
    // the next step allocates. S is a local, so it clears outright.
    // The tree has unwound, so both steps get every core.
    //
    // Trim first. Q and T come out of the tree ~2.4x longer than D digits (each
    // term adds ~35 digits to Q but only 14.18 to pi), and only their ratio is
    // used, to D digits. Dropping the same number of low bits from both leaves
    // the ratio right to a relative 2^-(Dbits+38) -- under 2^-37 of a unit in
    // the D-digit result, far inside what GUARD already absorbs for the floors
    // of S and of the division -- and turns a (2.4D x D) multiply and a
    // (3.4D / 2.4D) divide into (D x D) and (2D / D).
    {
        mp_bitcnt_t d_bits = (mp_bitcnt_t)((double)D * 3.3219280948873627) + 1;
        mp_bitcnt_t t_now = mpz_sizeinbase(sum.T, 2);
        if (t_now > d_bits + 64) {
            mp_bitcnt_t drop = t_now - (d_bits + 64);
            mpz_tdiv_q_2exp(sum.Q, sum.Q, drop);
            mpz_tdiv_q_2exp(sum.T, sum.T, drop);
            mpz_realloc2(sum.Q, mpz_sizeinbase(sum.Q, 2));     // hand the tails back
            mpz_realloc2(sum.T, mpz_sizeinbase(sum.T, 2));
        }
    }
    progress_phase("final multiply");
    big_mul(result, sum.Q, S, g_threads, true);
    mpz_clear(S);
    Triple::release(sum.Q);
    mpz_mul_ui(result, result, 426880);
    progress_phase("final division");
#ifdef USE_FLINT
    if (g_flint_final) {
        // FLINT divides by Newton iteration on top of fft_small. The operands
        // are borrowed read-only (no copy); only the quotient is copied back.
        fmpz_t num, den, quo;
        fmpz_init_set_readonly(num, result);
        fmpz_init_set_readonly(den, sum.T);
        fmpz_init(quo);
        _flint_set_num_workers(g_threads - 1);
        fmpz_tdiv_q(quo, num, den);
        _flint_set_num_workers(0);
        fmpz_clear_readonly(num);
        fmpz_clear_readonly(den);
        fmpz_get_mpz(result, quo);
        fmpz_clear(quo);
        flint_release_scratch(mpz_size(result) * 2);    // after the last fmpz is gone
    } else
#endif
    mpz_tdiv_q(result, result, sum.T);
    Triple::release(sum.T);

    // drop the guard digits: / 10^GUARD  ->  floor(pi * 10^digits). Declared here,
    // not up top: it holds 17 digits, so there is nothing to gain by sharing it
    // with the 10^(2D) above and ~2D digits to lose.
    mpz_t scale;
    mpz_init(scale);
    mpz_ui_pow_ui(scale, 10, GUARD);
    mpz_tdiv_q(result, result, scale);
    mpz_clear(scale);
}

// ---- Parallel base-10 conversion ------------------------------------------
// mpn_get_str is single-threaded, so split the number by powers of ten and
// convert the halves as OpenMP tasks. See DESIGN.md ("Parallel base-10 conversion").

static const unsigned long OUT_BASE = 1024;   // convert chunks this small with GMP
static const unsigned long OUT_PAR  = 32768;   // spawn tasks above this width

// Write x (0 <= x < 10^width) as exactly `width` decimal chars into out[0,width),
// left-padded with '0'. pw[i] = 10^(2^i); only entries with 2^i < width are read.
static void to_decimal(const mpz_t x, unsigned long width, char *out, mpz_t *pw)
{
    if (width <= OUT_BASE) {
        char *s = mpz_get_str(NULL, 10, x);
        size_t len = strlen(s);
        memset(out, '0', width - len);         // left-pad
        memcpy(out + (width - len), s, len);
        void (*freefn)(void *, size_t);         // free via GMP's allocator
        mp_get_memory_functions(NULL, NULL, &freefn);
        freefn(s, len + 1);
        return;
    }

    // split off the largest power-of-ten-of-two below width: x = hi*10^(2^k) + lo
    int k = 0;
    while ((2UL << k) < width) ++k;             // 2^(k+1) < width
    unsigned long lo_width = 1UL << k;
    unsigned long hi_width = width - lo_width;

    // hi/lo have <= hi_width/lo_width digits; preallocate (log2(10) bits/digit,
    // over-estimated) + guard so mpz_tdiv_qr doesn't realloc. See DESIGN.md
    // ("Preallocation bounds", last paragraph).
    mpz_t hi, lo;
    mpz_init2(hi, (mp_bitcnt_t)(hi_width * 3.3219280948873627) + 64);
    mpz_init2(lo, (mp_bitcnt_t)(lo_width * 3.3219280948873627) + 64);
    mpz_tdiv_qr(hi, lo, x, pw[k]);
    progress_node(width, hi_width, lo_width);   // the division is this node's work

    if (width > OUT_PAR) {
        #pragma omp task shared(hi)
        to_decimal(hi, hi_width, out, pw);
        to_decimal(lo, lo_width, out + hi_width, pw);
        #pragma omp taskwait
    } else {
        to_decimal(hi, hi_width, out, pw);
        to_decimal(lo, lo_width, out + hi_width, pw);
    }

    mpz_clear(hi);
    mpz_clear(lo);
}

// Write "3.<n digits>\n" of pi_int (= floor(pi*10^n)) to f.
static void write_pi(FILE *f, const mpz_t pi_int, unsigned long n)
{
    // pi_int is already the digit string we want: "3" followed by exactly n
    // decimals (3 <= pi < 4, so 10^n <= pi_int < 10^(n+1)). Convert it whole and
    // insert the point -- splitting the fractional part off first would cost a
    // 10^n and an n-digit remainder, both as large as the output itself.
    unsigned long width = n + 1;
    char *buf = new char[width];

    if (width <= OUT_BASE) {
        to_decimal(pi_int, width, buf, NULL);  // base case only; pw unused
    } else {
        // pw[i] = 10^(2^i) for i = 0 .. Kmax-1, built by repeated squaring.
        // Sized from width, not n: to_decimal reads up to pw[ceil(log2(width))-1].
        int Kmax = 0;
        while ((1UL << Kmax) < width) ++Kmax;
        mpz_t *pw = new mpz_t[Kmax];
        mpz_init_set_ui(pw[0], 10);
        for (int i = 1; i < Kmax; ++i) {
            mpz_init(pw[i]);
            mpz_mul(pw[i], pw[i - 1], pw[i - 1]);
        }

        progress_start(width);
        progress_phase("decimal digits", true);
#ifdef _OPENMP
        #pragma omp parallel
        #pragma omp single nowait
#endif
        to_decimal(pi_int, width, buf, pw);

        for (int i = 0; i < Kmax; ++i) mpz_clear(pw[i]);
        delete[] pw;
    }

    progress_phase("writing file");
    fputc(buf[0], f);                          // the leading '3'
    fputc('.', f);
    fwrite(buf + 1, 1, n, f);
    fputc('\n', f);

    delete[] buf;
}

// ---- Hexadecimal output ---------------------------------------------------
// Write "3.<hex digits>\n" of pi (base 16: 3.243F6A8885A308D3...) to f, from
// pi_int = floor(pi*10^n), so it works after a run, a merge or from a -b file
// alike. Returns the number of hex digits written (0 if n is too small).
//
// With m hex digits, q = floor(pi_int * 16^m / 10^n). pi*10^n lies in
// [pi_int, pi_int+1), so floor(pi*16^m) lies in [q, q_hi] with
// q_hi = floor(((pi_int+1)*16^m - 1) / 10^n) = q + floor((r + 16^m - 1) / 10^n),
// r the remainder. m is chosen so 16^m < 10^n / 2^32: then q_hi is q or q+1.
// When it is q+1 (odds ~2^-32), the trailing digits that the +1 could change
// are dropped, so every digit written is exact -- no guessing at a boundary.
// Cost: one 10^n and one (2n / n)-digit division; far cheaper than the decimal
// conversion, since GMP writes a power-of-two base in linear time.
static unsigned long write_pi_hex(FILE *f, const mpz_t pi_int, unsigned long n)
{
    double avail = (double)n * 3.3219280948873627 - 32.0;     // bits below 10^n / 2^32
    if (avail < 8.0) return 0;
    unsigned long m = (unsigned long)(avail / 4.0);

    progress_phase("hex digits");
    mpz_t num, den, q, r;
    mpz_inits(num, den, q, r, NULL);
    mpz_ui_pow_ui(den, 10, n);
    mpz_mul_2exp(num, pi_int, 4 * (mp_bitcnt_t)m);
#ifdef USE_FLINT
    if (g_flint_final) {
        fmpz_t fn, fd, fq, fr;
        fmpz_init_set_readonly(fn, num);
        fmpz_init_set_readonly(fd, den);
        fmpz_init(fq);
        fmpz_init(fr);
        _flint_set_num_workers(g_threads - 1);
        fmpz_tdiv_qr(fq, fr, fn, fd);
        _flint_set_num_workers(0);
        fmpz_clear_readonly(fn);
        fmpz_clear_readonly(fd);
        fmpz_get_mpz(q, fq);
        fmpz_get_mpz(r, fr);
        fmpz_clear(fq);
        fmpz_clear(fr);
        flint_release_scratch(mpz_size(num));               // after the last fmpz is gone
    } else
#endif
    mpz_tdiv_qr(q, r, num, den);
    mpz_clear(num);

    // r + 16^m - 1 >= 10^n  <=>  the upper end of the interval is q+1
    mpz_t up;
    mpz_init_set_ui(up, 1);
    mpz_mul_2exp(up, up, 4 * (mp_bitcnt_t)m);
    mpz_add(up, up, r);
    mpz_sub_ui(up, up, 1);
    if (mpz_cmp(up, den) >= 0) {
        // q and q+1 agree above the trailing run of F digits plus one digit
        while (m > 1 && (mpz_get_ui(q) & 0xF) == 0xF) { mpz_tdiv_q_2exp(q, q, 4); --m; }
        mpz_tdiv_q_2exp(q, q, 4);
        --m;
    }
    mpz_clears(den, r, up, NULL);

    char *s = mpz_get_str(NULL, -16, q);                    // "3243F6A8...", upper case
    size_t len = strlen(s);
    mpz_clear(q);
    progress_phase("writing file");
    fputc(s[0], f);
    fputc('.', f);
    fwrite(s + 1, 1, len - 1, f);
    fputc('\n', f);
    void (*free_fn)(void *, size_t);
    mp_get_memory_functions(NULL, NULL, &free_fn);
    free_fn(s, len + 1);
    return len - 1 == m ? m : 0;                            // 0 would mean a bug: 3 <= pi < 4
}
// ---------------------------------------------------------------------------

// Render a duration for printing. Milliseconds under 10 s (the benchmarking
// range), then fewer decimals, then minutes and hours, since "3601.00s" does
// not read as an hour:   2.787 s   /   42.15 s   /   2 min 05.3 s   /   1 h 02 min 09 s
static void format_secs(char *buf, size_t n, double s)
{
    if (s < 10.0)        snprintf(buf, n, "%.3f s", s);
    else if (s < 60.0)   snprintf(buf, n, "%.2f s", s);
    else if (s < 3600.0) snprintf(buf, n, "%d min %04.1f s", (int)(s / 60.0), s - 60.0 * (int)(s / 60.0));
    else                 snprintf(buf, n, "%d h %02d min %02d s", (int)s / 3600, (int)s / 60 % 60, (int)s % 60);
}

// 20000000 -> "20,000,000".
static const char *fmt_count(char *buf, size_t n, unsigned long long v)
{
    char tmp[32];
    int len = snprintf(tmp, sizeof tmp, "%llu", v);
    size_t o = 0;
    for (int i = 0; i < len && o + 2 < n; ++i) {
        if (i > 0 && (len - i) % 3 == 0) buf[o++] = ',';
        buf[o++] = tmp[i];
    }
    buf[o] = '\0';
    return buf;
}

// A percentage to one decimal, without a trailing ".0": 51, 50.6.
static const char *fmt_pct(char *buf, size_t n, double p)
{
    snprintf(buf, n, "%.1f", p);
    size_t len = strlen(buf);
    if (len > 2 && buf[len - 2] == '.' && buf[len - 1] == '0') buf[len - 2] = '\0';
    return buf;
}

// ---- Compact binary output ------------------------------------------------
// Decimal text costs one byte per digit. The integer floor(pi * 10^n) itself is
// log2(10)/8 = 0.415 bytes per digit, and pi's digits do not compress, so the
// raw integer is as small as a lossless file gets (hex text would be 0.83 and
// base 85 0.52 bytes per digit). Writing it also skips the decimal conversion.
// `--convert FILE` turns such a file back into the usual "3.1415..." text.
//
// Layout, all little-endian: 8 bytes magic "CHUDPI1\n", u64 digit count n,
// u64 byte count, then that many bytes of floor(pi * 10^n), least significant
// byte first.
static const char BIN_MAGIC[8] = {'C', 'H', 'U', 'D', 'P', 'I', '1', '\n'};

static void put_u64(unsigned char *b, uint64_t v)
{
    for (int i = 0; i < 8; ++i) b[i] = (unsigned char)(v >> (8 * i));
}
static uint64_t get_u64(const unsigned char *b)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)b[i] << (8 * i);
    return v;
}

static bool write_pi_binary(FILE *f, const mpz_t pi_int, unsigned long n)
{
    size_t bytes = (mpz_sizeinbase(pi_int, 2) + 7) / 8;
    unsigned char *buf = new unsigned char[bytes];
    size_t got = 0;
    mpz_export(buf, &got, -1, 1, 0, 0, pi_int);      // LSB first, byte units
    unsigned char hdr[24];
    memcpy(hdr, BIN_MAGIC, 8);
    put_u64(hdr + 8, n);
    put_u64(hdr + 16, got);
    bool ok = fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr &&
              fwrite(buf, 1, got, f) == got;
    delete[] buf;
    return ok;
}

// Read a file written by write_pi_binary. Returns false with a message on
// anything that is not one.
static bool read_pi_binary(const char *path, mpz_t pi_int, unsigned long *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    unsigned char hdr[24];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr || memcmp(hdr, BIN_MAGIC, 8) != 0) {
        fprintf(stderr, "%s: not a binary pi file (write one with -b)\n", path);
        fclose(f);
        return false;
    }
    uint64_t digits = get_u64(hdr + 8), bytes = get_u64(hdr + 16);
    // the payload must be the size an (n+1)-digit integer has, give or take a byte
    double expect = ((double)digits + 1.0) * 3.3219280948873627 / 8.0;
    if (digits < 1 || digits > 1000000000000ULL ||
        (double)bytes > expect + 2.0 || (double)bytes < expect - 2.0) {
        fprintf(stderr, "%s: header is inconsistent\n", path);
        fclose(f);
        return false;
    }
    unsigned char *buf = new unsigned char[bytes];
    bool ok = fread(buf, 1, bytes, f) == bytes;
    fclose(f);
    if (ok) mpz_import(pi_int, bytes, -1, 1, 0, 0, buf);
    else    fprintf(stderr, "%s: file is truncated\n", path);
    delete[] buf;
    *n = (unsigned long)digits;
    return ok;
}

// ---- Output folder --------------------------------------------------------
// Digit files are large and pile up, so they are kept out of the source tree:
// a bare file name ("pi.txt", "-o run3.txt") is placed in OUT_DIR, which is
// created on demand in the current directory. A name with a directory part
// ("../x.txt", "/tmp/x.txt", "./x.txt") is taken as written.
static const char OUT_DIR[] = "output";

static bool has_dir_part(const char *name)
{
    return strchr(name, '/') != NULL || strchr(name, '\\') != NULL;
}

// Rewrite a bare output name to OUT_DIR/name, creating the folder.
static void into_out_dir(char *name, size_t n)
{
    if (has_dir_part(name)) return;
#ifdef _WIN32
    _mkdir(OUT_DIR);
#else
    mkdir(OUT_DIR, 0755);                  // already existing is fine
#endif
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s/%s", OUT_DIR, name);
    snprintf(name, n, "%s", tmp);
}

// For a file to read: a bare name that is not in the current directory is
// looked for in OUT_DIR, so "--convert pi.bin" finds what "-b" wrote.
static void find_in_out_dir(char *name, size_t n)
{
    if (has_dir_part(name)) return;
    FILE *f = fopen(name, "rb");
    if (f) { fclose(f); return; }
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s/%s", OUT_DIR, name);
    f = fopen(tmp, "rb");
    if (f) { fclose(f); snprintf(name, n, "%s", tmp); }
}

// ---- Split runs: the series shared between computers ----------------------
// The two halves of the binary-splitting tree are independent, so they can be
// computed on different machines. `--part A-B` computes the terms from A% to
// B% of the series and saves that node's (P, Q, T); `--merge` loads the parts,
// multiplies them together left to right and runs the final step. The digit
// count must be the same on every machine: the term boundaries are derived
// from it, and --merge refuses parts that do not line up. planner.py works
// out the shares from each machine's --bench line.
//
// Part file, all little-endian: 8 bytes magic "CHUDPT1\n", then u64 digits,
// terms in the whole series, first term, end term, 1 if P is present, and the
// time the part took in microseconds (--merge uses it to suggest a better
// split). Then P (if present), Q and T, each as u64 sign (1 = negative), u64
// byte count, u64 FNV-1a checksum of the bytes, and the magnitude least
// significant byte first. The checksum is there because these files get
// copied between machines and a damaged one would otherwise just give wrong
// digits.
static const char PART_MAGIC[8] = {'C', 'H', 'U', 'D', 'P', 'T', '1', '\n'};
static const int MAX_PARTS = 64;
static const size_t PART_HEADER = 56;
static bool g_bench_quiet = false;     // --bench runs parts and merges without their own output

struct PartHeader { uint64_t digits, terms, lo, hi, has_p, micros; };

static uint64_t fnv1a(const unsigned char *p, size_t n)
{
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static bool write_part_field(FILE *f, const mpz_t x)
{
    size_t bytes = (mpz_sizeinbase(x, 2) + 7) / 8, got = 0;
    unsigned char *buf = (unsigned char *)malloc(bytes ? bytes : 1);
    if (!buf) return false;
    mpz_export(buf, &got, -1, 1, 0, 0, x);
    unsigned char hdr[24];
    put_u64(hdr, mpz_sgn(x) < 0 ? 1 : 0);
    put_u64(hdr + 8, got);
    put_u64(hdr + 16, fnv1a(buf, got));
    bool ok = fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr && fwrite(buf, 1, got, f) == got;
    free(buf);
    return ok;
}

static bool read_part_field(FILE *f, const char *path, mpz_t x)
{
    unsigned char hdr[24];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr) {
        fprintf(stderr, "%s: file is truncated\n", path);
        return false;
    }
    uint64_t neg = get_u64(hdr), bytes = get_u64(hdr + 8), sum = get_u64(hdr + 16);
    unsigned char *buf = (neg > 1 || bytes > ((uint64_t)1 << 44)) ? NULL
                         : (unsigned char *)malloc(bytes ? bytes : 1);
    if (!buf) {
        fprintf(stderr, "%s: damaged (bad field header)\n", path);
        return false;
    }
    bool ok = fread(buf, 1, bytes, f) == bytes;
    if (!ok)
        fprintf(stderr, "%s: file is truncated\n", path);
    else if (fnv1a(buf, bytes) != sum) {
        fprintf(stderr, "%s: checksum mismatch -- the file is damaged, copy it again\n", path);
        ok = false;
    }
    if (ok) {
        mpz_import(x, bytes, -1, 1, 0, 0, buf);
        if (neg) mpz_neg(x, x);
    }
    free(buf);
    return ok;
}

// Open a part file and read its header; the stream is left at the first field.
static FILE *open_part(const char *path, PartHeader *h)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    unsigned char hdr[PART_HEADER];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr || memcmp(hdr, PART_MAGIC, 8) != 0) {
        fprintf(stderr, "%s: not a part file (write one with --part)\n", path);
        fclose(f);
        return NULL;
    }
    h->digits = get_u64(hdr + 8);  h->terms = get_u64(hdr + 16);
    h->lo = get_u64(hdr + 24);     h->hi = get_u64(hdr + 32);
    h->has_p = get_u64(hdr + 40);  h->micros = get_u64(hdr + 48);
    if (h->digits < 1 || h->lo >= h->hi || h->hi > h->terms || h->has_p > 1 ||
        h->terms != series_terms((unsigned long)h->digits + GUARD)) {
        fprintf(stderr, "%s: header is inconsistent\n", path);
        fclose(f);
        return NULL;
    }
    return f;
}

static bool read_part(const char *path, Triple &t)
{
    PartHeader h;
    FILE *f = open_part(path, &h);
    if (!f) return false;
    bool ok = (!h.has_p || read_part_field(f, path, t.P)) &&
              read_part_field(f, path, t.Q) && read_part_field(f, path, t.T);
    fclose(f);
    return ok;
}

// Term index at `pct` percent of the series. Plain IEEE arithmetic, so every
// machine given the same digit count and the same percentage gets the same term.
static unsigned long long part_bound(unsigned long terms, double pct)
{
    if (pct <= 0.0) return 0;
    if (pct >= 100.0) return terms;
    return (unsigned long long)((double)terms * pct / 100.0 + 0.5);
}

// --part: compute the terms from `from`% to `to`% and write them to `path`.
static bool compute_part(unsigned long digits, double from, double to, const char *path)
{
    typedef std::chrono::steady_clock clock;
    unsigned long D = digits + GUARD;
    unsigned long terms = series_terms(D);
    unsigned long long lo = part_bound(terms, from), hi = part_bound(terms, to);
    if (hi <= lo) {
        fprintf(stderr, "--part: that range holds no terms at this digit count\n");
        return false;
    }
    unsigned long long count = hi - lo;
    bool need_p = hi < terms;            // the last part's P is never used
    int par_depth = tree_par_depth(count);

    auto s = clock::now();
    double base = 3.0 * log2_integral(lo, hi);
    set_flint_cap((double)t_bits(base, count, hi));
    Triple part(need_p ? p_bits(base, count) : 1, q_bits(base, count), t_bits(base, count, hi));
    progress_start(count);
    progress_phase("binary splitting", true);
#ifdef _OPENMP
    #pragma omp parallel
    #pragma omp single nowait
#endif
    bs(lo, hi, part, par_depth, need_p);
    double t_tree = std::chrono::duration<double>(clock::now() - s).count();
    char tb[64], c1[32], c2[32], c3[32];
    format_secs(tb, sizeof tb, t_tree);
    if (!g_bench_quiet)
        say("binary splitting: %s  (terms %s to %s of %s)\n", tb, fmt_count(c1, sizeof c1, lo),
            fmt_count(c2, sizeof c2, hi), fmt_count(c3, sizeof c3, terms));

    progress_phase("writing part file");
    s = clock::now();
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return false; }
    unsigned char hdr[PART_HEADER];
    memcpy(hdr, PART_MAGIC, 8);
    put_u64(hdr + 8, digits);  put_u64(hdr + 16, terms);
    put_u64(hdr + 24, lo);     put_u64(hdr + 32, hi);
    put_u64(hdr + 40, need_p ? 1 : 0);
    put_u64(hdr + 48, (uint64_t)(t_tree * 1e6));
    bool ok = fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr &&
              (!need_p || write_part_field(f, part.P)) &&
              write_part_field(f, part.Q) && write_part_field(f, part.T);
    long long size = ok ? (long long)ftell(f) : 0;
    ok = (fclose(f) == 0) && ok;
    progress_done();
    if (!ok) { fprintf(stderr, "%s: write failed\n", path); return false; }
    if (g_bench_quiet) return true;
    format_secs(tb, sizeof tb, std::chrono::duration<double>(clock::now() - s).count());
    say("part file:        %s  (%s, %.1f MB)\n", tb, path, (double)size / 1e6);
    return true;
}

// What plan_merge found, printed by main under the banner.
static char g_merge_report[8192];
static size_t g_merge_report_len = 0;
static void merge_report(const char *fmt, ...)
{
    if (g_merge_report_len >= sizeof g_merge_report) return;
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(g_merge_report + g_merge_report_len, sizeof g_merge_report - g_merge_report_len, fmt, ap);
    va_end(ap);
    if (k > 0) g_merge_report_len += (size_t)k;
}

// --merge, step 1: read the headers, put the files in series order and check
// that together they are exactly one run. Fills order[] and *digits, and
// prints how long each part took with the split that would have made them
// finish together -- the parts carry their own timings, so this needs no
// connection between the machines.
static bool plan_merge(char files[][512], int nfiles, int *order, unsigned long *digits)
{
    PartHeader h[MAX_PARTS];
    for (int i = 0; i < nfiles; ++i) {
        find_in_out_dir(files[i], 512);
        FILE *f = open_part(files[i], &h[i]);
        if (!f) return false;
        fclose(f);
        order[i] = i;
    }
    for (int i = 1; i < nfiles; ++i)                 // insertion sort by first term
        for (int j = i; j > 0 && h[order[j]].lo < h[order[j - 1]].lo; --j) {
            int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t;
        }
    const PartHeader &first = h[order[0]], &last = h[order[nfiles - 1]];
    for (int i = 0; i < nfiles; ++i) {
        const PartHeader &c = h[order[i]];
        if (c.digits != first.digits) {
            fprintf(stderr, "%s is for %llu digits but %s is for %llu: every part must be "
                    "computed with the same digit count\n", files[order[i]],
                    (unsigned long long)c.digits, files[order[0]], (unsigned long long)first.digits);
            return false;
        }
        if (i > 0 && c.lo != h[order[i - 1]].hi) {
            fprintf(stderr, "%s ends at term %llu but %s starts at term %llu: the parts %s\n",
                    files[order[i - 1]], (unsigned long long)h[order[i - 1]].hi, files[order[i]],
                    (unsigned long long)c.lo, c.lo < h[order[i - 1]].hi ? "overlap" : "leave a gap");
            return false;
        }
        if (i + 1 < nfiles && !c.has_p) {
            fprintf(stderr, "%s was computed as the last part and cannot be followed by another\n",
                    files[order[i]]);
            return false;
        }
    }
    if (first.lo != 0 || last.hi != last.terms) {
        fprintf(stderr, "the parts cover terms %llu to %llu of %llu: the %s of the series is missing\n",
                (unsigned long long)first.lo, (unsigned long long)last.hi,
                (unsigned long long)last.terms, first.lo != 0 ? "start" : "end");
        return false;
    }
    *digits = (unsigned long)first.digits;
    if (g_bench_quiet) return true;

    // Feedback. Each machine's speed is terms per second on its own part; the
    // balanced split gives each a share in proportion to that.
    double terms = (double)last.terms, total_rate = 0.0;
    bool timed = nfiles > 1;
    for (int i = 0; i < nfiles; ++i) {
        const PartHeader &c = h[order[i]];
        if (c.micros == 0) { timed = false; continue; }
        total_rate += (double)(c.hi - c.lo) / (double)c.micros;
    }
    g_merge_report_len = 0;
    g_merge_report[0] = '\0';
    char p1[16], p2[16], range[40];
    for (int i = 0; i < nfiles; ++i) {
        const PartHeader &c = h[order[i]];
        snprintf(range, sizeof range, "%s-%s%%", fmt_pct(p1, sizeof p1, 100.0 * (double)c.lo / terms),
                 fmt_pct(p2, sizeof p2, 100.0 * (double)c.hi / terms));
        merge_report("%-18s%-12s took %.1f s\n", i == 0 ? "Parts:" : "", range, (double)c.micros / 1e6);
    }
    if (timed) {
        merge_report("%-18sto finish together next time:", "");
        double at = 0.0;
        for (int i = 0; i < nfiles; ++i) {
            const PartHeader &c = h[order[i]];
            double share = 100.0 * ((double)(c.hi - c.lo) / (double)c.micros) / total_rate;
            double end = i + 1 < nfiles ? at + share : 100.0;
            merge_report("%s --part %s-%s", i ? "," : "", fmt_pct(p1, sizeof p1, at), fmt_pct(p2, sizeof p2, end));
            at = end;
        }
        merge_report("\n");
    }
    return true;
}

// acc = acc joined with the part r to its right (the merge rule in bs), one
// product at a time, each on every core, releasing operands as they are used
// up. need_p: whether another part follows.
static void merge_pair(Triple &acc, Triple &r, bool need_p)
{
    mpz_t t_left, t_right, q, pp;
    mpz_inits(t_left, t_right, q, pp, NULL);
    big_mul(t_left, acc.T, r.Q, g_threads);        // left.T * right.Q
    Triple::release(acc.T);
    big_mul(q, acc.Q, r.Q, g_threads);
    Triple::release(acc.Q);
    Triple::release(r.Q);
    big_mul(t_right, acc.P, r.T, g_threads);       // left.P * right.T
    Triple::release(r.T);
    if (need_p) big_mul(pp, acc.P, r.P, g_threads);
    Triple::release(acc.P);
    Triple::release(r.P);
    mpz_add(t_left, t_left, t_right);
    mpz_clear(t_right);
    mpz_swap(acc.T, t_left);
    mpz_swap(acc.Q, q);
    mpz_swap(acc.P, pp);
    mpz_clears(t_left, q, pp, NULL);
}

// --merge, step 2: load the parts in order, join them and finish. The square
// root runs beside the loading and merging, as it runs beside the tree in a
// whole run.
static bool merge_parts(mpz_t result, unsigned long digits, char files[][512],
                        const int *order, int nfiles)
{
    unsigned long D = digits + GUARD;
    {
        unsigned long terms = series_terms(D);
        double base = 3.0 * log2_integral(0, terms);
        set_flint_cap((double)t_bits(base, terms, terms));
    }
    g_par_depth = 0;

    mpz_t S;
    mpz_init(S);
    Triple acc;
    bool ok = true;
#ifdef _OPENMP
    #pragma omp parallel
    #pragma omp single nowait
#endif
    {
#ifdef _OPENMP
        #pragma omp task shared(S)
#endif
        compute_S(S, D);

        char what[48];
        snprintf(what, sizeof what, "reading part 1/%d", nfiles);
        progress_phase(what);
        ok = read_part(files[order[0]], acc);
        for (int i = 1; ok && i < nfiles; ++i) {
            Triple r;
            snprintf(what, sizeof what, "reading part %d/%d", i + 1, nfiles);
            progress_phase(what);
            ok = read_part(files[order[i]], r);
            snprintf(what, sizeof what, "joining part %d/%d", i + 1, nfiles);
            progress_phase(what);
            if (ok) merge_pair(acc, r, i + 1 < nfiles);
        }
        if (!ok) progress_done();
        else progress_phase("square root");   // shown only if it is still running
#ifdef _OPENMP
        #pragma omp taskwait
#endif
    }
    if (!ok) { mpz_clear(S); return false; }
    finish_pi(result, acc, S, D);
    return true;
}

// ---- System info ----------------------------------------------------------
// Printed before the run so benchmark output says what produced it.

// Pull one "key: value" field out of /proc/<file>. Returns false if not found.
#ifndef _WIN32
static bool proc_field(const char *path, const char *key, char *out, size_t n)
{
    FILE *f = fopen(path, "r");
    if (!f) return false;
    char line[512];
    size_t klen = strlen(key);
    bool found = false;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, klen) != 0) continue;
        char *v = strchr(line, ':');
        if (!v) continue;
        for (++v; *v == ' ' || *v == '\t'; ++v) {}       // skip separator space
        size_t len = strlen(v);
        while (len && (v[len - 1] == '\n' || v[len - 1] == '\r')) v[--len] = '\0';
        snprintf(out, n, "%s", v);
        found = true;
        break;
    }
    fclose(f);
    return found;
}
#endif

static void print_sysinfo(void)
{
    char cpu[160] = "unknown";
    double ram = 0, avail = 0, swap = 0;                 // GiB
    int logical = 1, cores = 0;                          // cores 0 = unknown

#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    logical = (int)si.dwNumberOfProcessors;
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        ram   = (double)ms.ullTotalPhys / (1024.0 * 1024.0 * 1024.0);
        avail = (double)ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
    }
    DWORD sz = sizeof cpu;
    RegGetValueA(HKEY_LOCAL_MACHINE,
                 "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                 "ProcessorNameString", RRF_RT_REG_SZ, NULL, cpu, &sz);
#else
    logical = (int)sysconf(_SC_NPROCESSORS_ONLN);
    proc_field("/proc/cpuinfo", "model name", cpu, sizeof cpu);
    char buf[64];
    if (proc_field("/proc/cpuinfo", "cpu cores", buf, sizeof buf))
        cores = atoi(buf);
    // /proc/meminfo values are in kB
    if (proc_field("/proc/meminfo", "MemTotal", buf, sizeof buf))
        ram = atof(buf) / (1024.0 * 1024.0);
    if (proc_field("/proc/meminfo", "MemAvailable", buf, sizeof buf))
        avail = atof(buf) / (1024.0 * 1024.0);
    if (proc_field("/proc/meminfo", "SwapTotal", buf, sizeof buf))
        swap = atof(buf) / (1024.0 * 1024.0);
#endif

    int threads = logical;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    printf("CPU:              %s\n", cpu);
    // "cores" is whatever the OS claims. Under a VM (WSL2) that topology is
    // synthesised and can disagree with the physical chip -- a hybrid P/E-core
    // CPU gets flattened -- so it's labelled as reported, not asserted.
    if (cores > 0)
        printf("Threads:          %d OpenMP | %d logical | %d cores (as reported)\n",
               threads, logical, cores);
    else
        printf("Threads:          %d OpenMP | %d logical\n", threads, logical);
    printf("Memory:           %.1f GiB total | %.1f GiB available", ram, avail);
    if (swap > 0)
        printf(" | %.1f GiB swap", swap);
    printf("\n");
#ifndef _OPENMP
    printf("                  (built without OpenMP -- single-threaded)\n");
#endif
}

// ---- Engine choice --------------------------------------------------------
// Predicted peak memory of the binary-splitting phase, in bytes.
//
// The mixes choose_engine picks from, most FLINT first. Each is a setting of
// (g_flint_final, g_gmp_top, g_seq_merge) with its measured peak, in bytes per
// digit, on 1 / 2 / 4 / 8 / 16 threads.
//
// Measured on an i5-13500H, WSL with 12 GB, 16 threads, 100M digits:
//     all FLINT                                    15.3 s   29.4 B/digit
//     FLINT, root merge one product at a time      15.4-17 s  18.5 B/digit
//     FLINT, root on GMP, top 3 merges one at a time  21-22 s  11.4 B/digit
//     all GMP                                      28.7 s   16.1 B/digit
// Nearly all of FLINT's extra memory is the root merge: three root-sized
// products in flight, each with its FFT scratch. Running them one after the
// other gives most of that back for almost no time, because a FLINT product
// alone on every core is about as fast as three sharing them. That replaced
// the earlier second rung, "root merge on GMP" (same memory, 1-2 s slower).
// Below it the root product itself is the peak, so the leanest mix moves the
// root to GMP and takes the next two levels one product at a time as well:
// less memory than all-GMP at three quarters of its time. "All GMP" is kept
// for --mix 3 and for builds without FLINT. An earlier rung, "top 2 levels on
// GMP" (17.6 s, 16.1 B/digit), sat between the last two and was dropped.
//
// Peaks are roughly linear in digits. Measured B/digit, 2026-12-06:
//     threads                 1      2      4      8      16
//     all FLINT             13.8     -    25.0     -    29.0-32.2
//     FLINT, root 1-at-a-time 12.6  14.0  17.0   17.2   18.4-18.9
//     root GMP, top 3 1-a-a-t  8.9   8.8  10.2   10.7   11.4-14.8
//     all GMP                9.1     -    15.7     -    16.1-17.7
// (1 thread at 50M; 2-8 threads at 100M; 16 threads at 50M, 100M and 200M.)
// Peaks also vary from run to run with how the tasks overlap: mix 1 at 200M
// read 3504, 3506 and then 4647 MiB (23.2 B/digit) on the same command, so
// its 16-thread entry is set from the worst of those, and 8 threads moved up
// with it.
// The leanest mix is the least linear -- 14.8, 11.4 and 13.3 B/digit at 50M,
// 100M and 200M -- so its row is scaled from the worst of those. The tables
// are the measurements rounded up ~10%; where a column was not measured it is
// interpolated, and more than 16 threads is assumed to cost what 16 does.
struct Mix {
    const char *name;
    bool flint_final;
    int gmp_top;
    int seq_merge;                  // g_seq_merge
    double bytes_per_digit[5];      // 1, 2, 4, 8, 16 threads
};
static const Mix MIXES[] = {
    {"FLINT",                                           true,  0,              0, {15.5, 21.0, 27.5, 31.0, 35.0}},
    {"FLINT, root merge one product at a time",         true,  0,              1, {14.0, 15.5, 19.0, 22.0, 25.0}},
    {"FLINT, root on GMP, top 3 merges one at a time",  true,  1,              3, {10.0, 11.5, 13.5, 14.5, 16.5}},
    {"GMP",                                             false, GMP_WHOLE_TREE, 0, {10.0, 14.0, 17.5, 19.0, 20.0}},
};
static const int N_MIXES = (int)(sizeof MIXES / sizeof MIXES[0]);
static const int MIX_GMP = N_MIXES - 1;

// Predicted peak memory of the binary-splitting phase for one mix, in bytes.
static double predict_peak_bytes(unsigned long digits, int threads, const Mix &m)
{
    double l = threads > 1 ? log2((double)threads) : 0.0;
    if (l > 4.0) l = 4.0;
    int i = (int)l;
    if (i > 3) i = 3;
    double per_digit = m.bytes_per_digit[i] + (m.bytes_per_digit[i + 1] - m.bytes_per_digit[i]) * (l - i);
    return 64.0 * 1048576.0 + per_digit * (double)digits;
}

// Free RAM and free swap, in bytes (0 where unknown).
static void mem_free_bytes(double *ram, double *swap)
{
    *ram = *swap = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) *ram = (double)ms.ullAvailPhys;
#else
    char buf[64];
    if (proc_field("/proc/meminfo", "MemAvailable", buf, sizeof buf)) *ram = atof(buf) * 1024.0;
    if (proc_field("/proc/meminfo", "SwapFree", buf, sizeof buf))     *swap = atof(buf) * 1024.0;
#endif
}

// Pick this run's mix and set g_flint_final / g_gmp_top.
// `force`: 0 = by memory, otherwise 1 + an index into MIXES (--mix N).
//
// By memory: the most-FLINT mix whose predicted peak fits in free RAM plus at
// most SWAP_ALLOWANCE of swap. Past RAM, FLINT thrashes -- at 450M digits on
// this 14 GB machine an early all-FLINT build took 1420 s against 153 s for
// GMP, which fitted -- and letting 2 GiB of swap through was already a loss
// (170M digits: 72 s, where 150M in RAM took 24-30 s), hence 1 GiB. If nothing
// fits, the leanest FLINT mix is used anyway: it needs less than all-GMP and
// is faster, so there is nothing better to fall back to. Whenever the pick is
// predicted not to fit in free RAM, swap hints are switched on (see above).
// `hints`: swap hints -1 = off, 1 = on, 0 = on when the pick is predicted not
// to fit in free RAM.
static void choose_engine(unsigned long digits, int threads, int force, int hints, bool quiet)
{
    const double SWAP_ALLOWANCE = 1.0 * 1073741824.0;
    const double GiB = 1073741824.0;
    double ram, swap;
    mem_free_bytes(&ram, &swap);
    double budget = ram + (swap < SWAP_ALLOWANCE ? swap : SWAP_ALLOWANCE);

    int pick = MIX_GMP;
    const char *why = "built without FLINT";
#ifdef USE_FLINT
    if (force > 0) { pick = force - 1; why = "chosen by flag"; }
    else {
        pick = MIX_GMP - 1;                   // leanest mix that still uses FLINT
        why = "nothing fits in free RAM; leanest mix";
        for (int i = 0; i < MIX_GMP; ++i)
            if (ram <= 0 || predict_peak_bytes(digits, threads, MIXES[i]) <= budget) {
                pick = i;
                why = i == 0 ? "fits in free RAM" : "most FLINT that fits in free RAM";
                break;
            }
    }
#else
    if (force > 0 && force - 1 != MIX_GMP) fprintf(stderr, "note: built without FLINT, using GMP\n");
#endif
    g_flint_final = MIXES[pick].flint_final;
    g_gmp_top     = MIXES[pick].gmp_top;
    g_seq_merge   = MIXES[pick].seq_merge;
    g_mix_index   = pick;

    double need = predict_peak_bytes(digits, threads, MIXES[pick]);
    g_swap_hints = hints > 0 || (hints == 0 && ram > 0 && need > ram);
    if (!quiet) {
        printf("Engine:           mix %d, %s\n", pick, MIXES[pick].name);
        printf("                  %s | predicted peak %.1f GiB", why, need / GiB);
#ifdef USE_FLINT
        if (pick != 0)
            printf(" (all-FLINT: %.1f GiB)", predict_peak_bytes(digits, threads, MIXES[0]) / GiB);
#endif
        printf("%s\n", g_swap_hints ? " | swap hints on" : "");
    }
    if (ram > 0 && need > ram + swap)
        fprintf(stderr, "warning: predicted peak %.1f GiB exceeds RAM + swap (%.1f GiB); "
                        "the run may be killed\n", need / GiB, (ram + swap) / GiB);
    else if (ram > 0 && need > budget)
        fprintf(stderr, "warning: predicted peak %.1f GiB exceeds free RAM (%.1f GiB); "
                        "expect heavy swapping\n", need / GiB, ram / GiB);
}

// Peak resident set since process start, in MiB (0 if unavailable). This is a
// high-water mark the kernel maintains for us, so reading it at the end reports
// the true peak -- no sampling, and no need to catch the tree mid-descent.
static double peak_rss_mb(void)
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    return 0.0;
#else
    // VmHWM is the peak; VmRSS would only be the value at this instant.
    char buf[64];
    if (proc_field("/proc/self/status", "VmHWM", buf, sizeof buf))
        return atof(buf) / 1024.0;               // kB -> MiB
    // No /proc: ru_maxrss is the same figure, in kB on Linux.
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0)
        return (double)ru.ru_maxrss / 1024.0;
    return 0.0;
#endif
}

// Render a byte count the way the run is usually discussed: MiB up to ~1 GiB,
// GiB past that, since a peak in the GB range is what limits digit counts.
static void format_mem(char *buf, size_t n, double mb)
{
    if (mb < 1024.0)
        snprintf(buf, n, "%.1f MiB", mb);
    else
        snprintf(buf, n, "%.2f GiB (%.0f MiB)", mb / 1024.0, mb);
}

// ---- Swap use ----------------------------------------------------------------
// Two figures, both peaks, plus how often a thread waited for the disk:
//  - this run's memory in swap: VmSwap, the kernel's count of the process's
//    pages that are in swap and not in RAM;
//  - swap space taken: how far the system's used swap (SwapTotal - SwapFree)
//    rose above where it was when the run started. This is what fills the swap
//    file. It is higher than the first, because a page read back from swap
//    keeps its slot until it is written to again; it also counts any other
//    program's pages pushed out meanwhile, which is usually what this run
//    caused.
//  - waits: getrusage's major faults, exact and per process (they also count
//    the few file pages read at start-up).
// Linux keeps a high-water mark for resident memory (VmHWM) but not for swap,
// so the peaks are sampled by a thread every SWAP_SAMPLE_MS. The sampler must
// not allocate: under memory pressure an allocation stalls in reclaim just when
// swap peaks, and the first version, which used fopen, read 1286 MiB where an
// outside sampler at 1 ms saw 1375. So both files stay open and are re-read
// with pread into static buffers; the kernel keeps its output buffer for an
// open /proc file between reads.
// Checked 2026-12-06 in nine capped runs (whole runs, a part and a -b run;
// mixes 0-2, hints on and off, caps 400-1300 MiB, up to 2.5 GiB in swap):
// the first figure was within 3 MiB of an outside sampler reading VmSwap every
// 1 ms, the second within 1 MiB of the cgroup's own memory.swap.peak. The
// sampler's cost did not show in timings (50M, three interleaved pairs, within
// run-to-run noise).
// Linux only (it reads /proc); Windows has no per-process figure for memory
// paged out, so there the report is left out.
#ifdef __linux__
static const int SWAP_SAMPLE_MS = 10;
static std::atomic<long> g_swap_peak_kb{0};       // VmSwap
static std::atomic<long> g_swap_now_kb{0};        // VmSwap at the last sample
static std::atomic<long> g_swapsys_peak_kb{0};    // rise in system used swap
static long g_swapsys_base_kb = 0;
static int g_status_fd = -1, g_meminfo_fd = -1;
static std::mutex g_swap_mu;                      // guards the buffers below
static char g_proc_buf[8192];

static long proc_buf_field(int fd, const char *key)
{
    ssize_t n = pread(fd, g_proc_buf, sizeof g_proc_buf - 1, 0);
    if (n <= 0) return -1;
    g_proc_buf[n] = '\0';
    size_t k = strlen(key);
    for (char *p = g_proc_buf; *p; ++p) {
        if (strncmp(p, key, k) == 0) return atol(p + k);
        p = strchr(p, '\n');
        if (!p) break;
    }
    return -1;
}

static long swapsys_used_kb(void)
{
    long total = proc_buf_field(g_meminfo_fd, "SwapTotal:");
    long free_ = proc_buf_field(g_meminfo_fd, "SwapFree:");
    return (total < 0 || free_ < 0) ? -1 : total - free_;
}

static void atomic_max(std::atomic<long> &a, long v)
{
    long p = a.load(std::memory_order_relaxed);
    while (v > p && !a.compare_exchange_weak(p, v, std::memory_order_relaxed)) {}
}

static void swap_sample(void)
{
    if (g_status_fd < 0) return;
    std::lock_guard<std::mutex> lk(g_swap_mu);
    long now = proc_buf_field(g_status_fd, "VmSwap:");
    if (now >= 0) g_swap_now_kb = now;
    atomic_max(g_swap_peak_kb, now);
    long used = swapsys_used_kb();
    if (used >= 0) atomic_max(g_swapsys_peak_kb, used - g_swapsys_base_kb);
}

// Start both peaks again from now (--bench does this before every step).
static void swap_reset(void)
{
    if (g_status_fd < 0) return;
    {
        std::lock_guard<std::mutex> lk(g_swap_mu);
        long used = swapsys_used_kb();
        if (used >= 0) g_swapsys_base_kb = used;
        g_swap_peak_kb = 0;
        g_swapsys_peak_kb = 0;
    }
    swap_sample();
}

static long major_faults(void)
{
    struct rusage ru;
    return getrusage(RUSAGE_SELF, &ru) == 0 ? ru.ru_majflt : 0;
}
#endif

// Lives for the run (a local in main): one thread that samples swap every
// WATCH_TICK_MS (Linux, when the system has swap) and redraws the progress
// line every PROGRESS_DRAW_MS (when progress is on). On the way out of main it
// stops and the line is wiped.
static const int WATCH_TICK_MS = 10;
static const int PROGRESS_DRAW_MS = 250;
struct RunWatch {
    bool swap_on = false;
    bool running = false;
    bool stop = false;
    long faults0 = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    RunWatch()
    {
#ifdef __linux__
        g_status_fd = open("/proc/self/status", O_RDONLY | O_CLOEXEC);
        g_meminfo_fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
        if (g_status_fd >= 0 && g_meminfo_fd >= 0 && proc_buf_field(g_meminfo_fd, "SwapTotal:") > 0
            && proc_buf_field(g_status_fd, "VmSwap:") >= 0) {
            mlock(g_proc_buf, sizeof g_proc_buf);      // best effort: keep it out of swap
            swap_reset();
            faults0 = major_faults();
            swap_on = true;
        } else {
            close_fds();
        }
#endif
        if (!swap_on && !g_progress_on) return;
        try {
            th = std::thread([this] {
                const int draw_every = PROGRESS_DRAW_MS / WATCH_TICK_MS;
                std::unique_lock<std::mutex> lk(mu);
                for (int tick = 0; !stop; ++tick) {
                    lk.unlock();
                    double swap_mib = 0.0;
#ifdef __linux__
                    if (swap_on) {
                        swap_sample();
                        swap_mib = g_swap_now_kb.load() / 1024.0;
                    }
#endif
                    if (g_progress_on && tick % draw_every == 0) progress_draw(swap_mib);
                    lk.lock();
                    cv.wait_for(lk, std::chrono::milliseconds(WATCH_TICK_MS), [this] { return stop; });
                }
            });
            running = true;
        } catch (...) {}
    }
    ~RunWatch()
    {
        if (running) {
            { std::lock_guard<std::mutex> lk(mu); stop = true; }
            cv.notify_all();
            th.join();
        }
        progress_done();
#ifdef __linux__
        close_fds();
#endif
    }
#ifdef __linux__
    static void close_fds()
    {
        if (g_status_fd >= 0) close(g_status_fd);
        if (g_meminfo_fd >= 0) close(g_meminfo_fd);
        g_status_fd = g_meminfo_fd = -1;
    }
#endif
};

// Two lines after "peak memory"; nothing when the system has no swap.
static void print_swap(RunWatch &w)
{
#ifdef __linux__
    if (!w.swap_on) return;
    swap_sample();
    double mine = g_swap_peak_kb.load() / 1024.0, space = g_swapsys_peak_kb.load() / 1024.0;
    long waits = major_faults() - w.faults0;
    if (mine == 0.0 && space < 1.0) { say("swap:             none\n"); return; }
    char mbuf[64], sbuf[64];
    format_mem(mbuf, sizeof mbuf, mine);
    format_mem(sbuf, sizeof sbuf, space > 0.0 ? space : 0.0);
    say("swap:             peak %s of this run in swap; swap space in use rose by up to %s\n", mbuf, sbuf);
    printf("                  threads waited for the disk %ld times\n", waits);
#else
    (void)w;
#endif
}

// Parse a digit count, accepting a k/M/G suffix and scientific notation so that
// "200M" or "2e8" can stand in for counting zeros. The mantissa may be
// fractional ("2.5M"); the result is rounded. Returns false on anything else,
// which is also how "-p" decides whether the word after it is a filename.
static bool parse_digits(const char *s, unsigned long *out)
{
    char *end;
    double v = strtod(s, &end);
    if (end == s) return false;
    switch (*end) {
        case 'k': case 'K': v *= 1e3; ++end; break;
        case 'm': case 'M': v *= 1e6; ++end; break;
        case 'g': case 'G': v *= 1e9; ++end; break;
        default: break;
    }
    // the range test also rejects inf/nan, which strtod would otherwise accept
    if (*end != '\0' || !(v >= 1.0) || v > 1e12) return false;
    *out = (unsigned long)(v + 0.5);
    return true;
}

// Does argv[i] name this flag? Matches both the separated form ("-t 8", *val
// left NULL for the caller to fill from argv[i+1]) and the joined one ("-t=8").
static bool is_flag(const char *arg, const char *flag, const char **val)
{
    size_t n = strlen(flag);
    if (strncmp(arg, flag, n) != 0) return false;
    if (arg[n] == '\0') { *val = NULL;        return true; }
    if (arg[n] == '=')  { *val = arg + n + 1; return true; }
    return false;                    // a longer flag that merely starts the same
}

// ---- Benchmark helpers (--bench) ------------------------------------------
// Memory bandwidth in GB/s (bytes read + bytes written): each of `threads`
// threads copies its own 16 MiB block, well past the caches, eight times.
// Large multiplies are limited by this as much as by the cores, which is why
// it is reported next to the timings.
static double bench_membw(int threads)
{
    const size_t N = (size_t)16 << 20;
    const int REPS = 8;
    char **src = new char *[threads], **dst = new char *[threads];
    bool ok = true;
    for (int i = 0; i < threads; ++i) {
        src[i] = (char *)malloc(N);
        dst[i] = (char *)malloc(N);
        if (!src[i] || !dst[i]) { ok = false; continue; }
        memset(src[i], i + 1, N);
        memset(dst[i], 0, N);
    }
    double gbs = 0.0;
    if (ok) {
        volatile unsigned long sink = 0;
        auto s0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
        #pragma omp parallel for num_threads(threads) schedule(static, 1)
#endif
        for (int i = 0; i < threads; ++i) {
            unsigned long local = 0;
            for (int r = 0; r < REPS; ++r) {
                src[i][r] = (char)r;                  // keep each copy a real one
                memcpy(dst[i], src[i], N);
                local += (unsigned char)dst[i][N - 1 - r] + (unsigned char)dst[i][r];
            }
#ifdef _OPENMP
            #pragma omp atomic
#endif
            sink += local;
        }
        double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        if (t > 0) gbs = 2.0 * (double)threads * REPS * (double)N / t / 1e9;
    }
    for (int i = 0; i < threads; ++i) { free(src[i]); free(dst[i]); }
    delete[] src;
    delete[] dst;
    return gbs;
}

// Peak RSS of the run just finished, in GiB. On Linux the high-water mark is
// reset before each run (clear_refs), so every mix gets its own figure;
// elsewhere this is the process peak so far, which only ever grows.
static long g_bench_swap_kb = 0;           // most any bench step had in swap
static void bench_reset_peak(void)
{
#ifdef __linux__
    FILE *f = fopen("/proc/self/clear_refs", "w");
    if (f) { fputs("5", f); fclose(f); }
#endif
#ifdef __linux__
    swap_reset();
#endif
}
static double bench_peak_gib(void)
{
#ifdef __linux__
    swap_sample();
    if (g_swap_peak_kb.load() > g_bench_swap_kb) g_bench_swap_kb = g_swap_peak_kb.load();
    if (g_swapsys_peak_kb.load() > g_bench_swap_kb) g_bench_swap_kb = g_swapsys_peak_kb.load();
#endif
#ifdef __linux__
    char buf[64];
    if (proc_field("/proc/self/status", "VmHWM", buf, sizeof buf)) return atof(buf) / 1048576.0;
#endif
    return peak_rss_mb() / 1024.0;
}

static void usage(const char *prog)
{
    printf("Usage: %s [digits] [options]\n"
           "\n"
           "  digits            decimals of pi to compute; prompts if omitted.\n"
           "                    Accepts a k/M/G suffix or exponent: 50M, 2.5M, 1e8\n"
           "\n"
           "  -o, --out [FILE]  also write the digits out (default: pi.txt).\n"
           "                    Output files with no directory in their name go\n"
           "                    into the output/ folder, created if needed\n"
           "                    -p and --print are accepted as aliases\n"
           "  -b, --binary [FILE]  write the digits as a compact binary file\n"
           "                    (default: pi.bin), 0.415 bytes per digit\n"
           "  -x, --hex [FILE]  also write pi in base 16, 3.243F6A88... (default:\n"
           "                    pi-hex.txt); about 0.83 hex digits per decimal\n"
           "                    digit, every one exact\n"
           "  --convert FILE    read a -b file and write it as decimal text to\n"
           "                    the -o file (default: pi.txt), or as hex with -x;\n"
           "                    computes nothing\n"
           "  --mix N           which library does the big multiplications. By default\n"
           "                    the program takes the fastest mix that fits in free\n"
           "                    RAM; --mix picks one by hand:\n"
           "                      0  FLINT everywhere (fastest, most memory)\n"
           "                      1  FLINT, root merge one product at a time\n"
           "                      2  FLINT, root on GMP, top 3 merges one at a time\n"
           "                         (least memory)\n"
           "                      3  GMP only\n"
           "  --hints, --no-hints  force swap hints on or off (default: on when the\n"
           "                    run is not expected to fit in free RAM)\n"
           "  --part A-B        compute only the terms from A%% to B%% of the series\n"
           "                    and save them as output/part-A-B.bin, so several\n"
           "                    computers can share one run (same digit count on each)\n"
           "  --merge FILES...  join part files that together cover 0-100 and finish;\n"
           "                    takes the digit count from the files. Use with -o / -b\n"
           "  --bench           measure this computer: time and peak memory of every\n"
           "                    mix at 50M digits (or the count given), of a split\n"
           "                    into two parts and of the merge, how time grows with\n"
           "                    size, memory bandwidth, CPU and RAM. Ends with a\n"
           "                    BENCH line for planner.py, which works out the --part\n"
           "                    shares for several computers; the line is also saved\n"
           "                    as output/bench-HOSTNAME.txt. Takes 1-2 minutes;\n"
           "                    close other programs first, they distort it\n"
           "  -t, --threads N   OpenMP threads to use (default: all)\n"
           "  -q, --quiet       skip the system info banner\n"
           "  --no-progress     no progress line (it is only drawn when the\n"
           "                    terminal shows stderr, never into a file)\n"
           "  -h, --help        this message\n"
           "\n"
           "Options take their value joined or separated: -t8 is not accepted,\n"
           "but -t 8 and -t=8 both are.\n"
           "\n"
           "  %s 50M -t 8            50M digits on 8 threads, no output file\n"
           "  %s 1e6 -o pi1m.txt     one million digits, written to pi1m.txt\n"
           "  %s 1G -b               a billion digits, stored in 415 MB as pi.bin\n"
           "  %s --convert pi.bin    pi.bin back to decimal text in pi.txt\n"
           "  %s 10M -x              pi in hexadecimal, written to pi-hex.txt\n"
           "\n"
           "Two computers (python3 planner.py works out the shares):\n"
           "  %s --bench             on each computer\n"
           "  %s 1G --part 0-60      on computer A\n"
           "  %s 1G --part 60-100    on computer B; copy its part file to A's output/\n"
           "  %s --merge part-0-60.bin part-60-100.bin -b    on computer A\n"
           "\n"
           "With no digits argument the original interactive prompts are used.\n",
           prog, prog, prog, prog, prog, prog, prog, prog, prog, prog);
}

int main(int argc, char **argv)
{
    // Raise scheduling priority so background processes preempt us less. Doesn't
    // speed up the math itself; just trims scheduling jitter on a busy machine.
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#else
    setpriority(PRIO_PROCESS, 0, -10);   // needs privilege to go negative
#endif

// Note: capping glibc's per-thread malloc arenas (mallopt(M_ARENA_MAX, 2))
// cuts peak RSS by ~30% at 50M digits, but costs enough time to not be worth
// it -- the workers end up contending for the two arenas. Left out on purpose.
// It can still be tried from the outside with MALLOC_ARENA_MAX=2 in the env.
//
// What does pay: pinning the mmap threshold. By default glibc raises it every
// time a large block is freed (up to 32 MB), after which blocks of that size
// come from the heap and are kept there when freed -- and this program frees
// operands of every size all the way up the tree. With the threshold fixed,
// every block of 256 KiB or more is its own mapping and goes straight back to
// the system on free. Measured on 16 threads: at 100M digits GMP 2.39 -> 1.53
// GiB peak and FLINT 3.5 -> 2.9 GiB; at 50M GMP 1.39 -> 0.82 GiB and FLINT
// 2.07 -> 1.47 GiB, for about 3-4% more time (three interleaved pairs, noisy).
// (4 MB saves about a third as much; 32 MB is worse than the default.)
#ifdef __GLIBC__
    mallopt(M_MMAP_THRESHOLD, 256 * 1024);
#endif

    unsigned long n = 0;
    bool have_n = false, print = false, have_file = false, quiet = false;
    bool binary = false, hex = false;
    int threads = 0;                     // 0 = leave OpenMP's default alone
    int force_engine = 0;                // 0 = decide by memory, else 1 + mix index
    int hints = 0;                       // swap hints: 0 = decide, 1 = on, -1 = off
    char filename[512] = "pi.txt";
    char binname[512] = "pi.bin";
    char hexname[512] = "pi-hex.txt";
    char convert[512] = "";              // --convert source; empty = compute
    bool part = false, merge = false, bench = false, no_progress = false;
    double part_from = 0.0, part_to = 100.0;
    char partname[512] = "";
    static char merge_files[MAX_PARTS][512];
    int merge_order[MAX_PARTS], n_merge = 0;

    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i], *val = NULL;
        char *end = NULL;

        if (is_flag(a, "-h", &val) || is_flag(a, "--help", &val)) {
            usage(argv[0]);
            return 0;
        } else if (is_flag(a, "-q", &val) || is_flag(a, "--quiet", &val)) {
            quiet = true;
        } else if (is_flag(a, "-o",     &val) || is_flag(a, "--out",   &val) ||
                   is_flag(a, "-p",     &val) || is_flag(a, "--print", &val)) {
            print = true;
            // The filename is optional. A following word is taken as one only if
            // it isn't the digit count: "./main -o 1M" means 1M digits to the
            // default pi.txt, not a file called "1M". Use -o=1M to force that.
            if (!val && i + 1 < argc && argv[i + 1][0] != '-') {
                unsigned long ignored;
                if (!parse_digits(argv[i + 1], &ignored))
                    val = argv[++i];
            }
            if (val && *val != '\0') {
                snprintf(filename, sizeof filename, "%s", val);
                have_file = true;
            }
        } else if (is_flag(a, "-b", &val) || is_flag(a, "--binary", &val)) {
            binary = true;
            // optional filename, same rule as -o
            if (!val && i + 1 < argc && argv[i + 1][0] != '-') {
                unsigned long ignored;
                if (!parse_digits(argv[i + 1], &ignored))
                    val = argv[++i];
            }
            if (val && *val != '\0')
                snprintf(binname, sizeof binname, "%s", val);
        } else if (is_flag(a, "-x", &val) || is_flag(a, "--hex", &val)) {
            hex = true;
            // optional filename, same rule as -o
            if (!val && i + 1 < argc && argv[i + 1][0] != '-') {
                unsigned long ignored;
                if (!parse_digits(argv[i + 1], &ignored))
                    val = argv[++i];
            }
            if (val && *val != '\0')
                snprintf(hexname, sizeof hexname, "%s", val);
        } else if (is_flag(a, "--convert", &val)) {
            if (!val && i + 1 < argc) val = argv[++i];
            if (!val || *val == '\0') {
                fprintf(stderr, "--convert needs a file written with -b\n");
                return 1;
            }
            snprintf(convert, sizeof convert, "%s", val);
        } else if (is_flag(a, "--part", &val)) {
            if (!val && i + 1 < argc) val = argv[++i];
            bool good = val && *val != '\0';
            if (good) {
                part_from = strtod(val, &end);
                good = end != val && *end == '-';
                if (good) {
                    const char *second = end + 1;
                    part_to = strtod(second, &end);
                    good = end != second && *end == '\0';
                }
            }
            if (!good || !(part_from >= 0.0 && part_from < part_to && part_to <= 100.0)) {
                fprintf(stderr, "--part needs a range in percent of the series, like 0-50 or 50-100\n");
                return 1;
            }
            part = true;
            snprintf(partname, sizeof partname, "part-%s.bin", val);
        } else if (is_flag(a, "--merge", &val)) {
            merge = true;
            if (val && *val != '\0')
                snprintf(merge_files[n_merge++], 512, "%s", val);
        } else if (is_flag(a, "--bench", &val)) {
            bench = true;
        } else if (is_flag(a, "--no-progress", &val)) {
            no_progress = true;
        } else if (is_flag(a, "--hints", &val)) {
            hints = 1;
        } else if (is_flag(a, "--no-hints", &val)) {
            hints = -1;
        } else if (is_flag(a, "--mix", &val)) {
            if (!val && i + 1 < argc) val = argv[++i];
            long v = val ? strtol(val, &end, 10) : -1;
            if (!val || *end != '\0' || v < 0 || v >= N_MIXES) {
                fprintf(stderr, "--mix needs a number from 0 (FLINT everywhere) to %d (GMP only)\n", N_MIXES - 1);
                return 1;
            }
            force_engine = 1 + (int)v;
        } else if (is_flag(a, "-t", &val) || is_flag(a, "--threads", &val)) {
            if (!val && i + 1 < argc) val = argv[++i];
            long v = val ? strtol(val, &end, 10) : 0;
            if (!val || *end != '\0' || v < 1 || v > 4096) {
                fprintf(stderr, "%s needs a thread count >= 1\n", a);
                return 1;
            }
            threads = (int)v;
        } else if (a[0] == '-' && a[1] != '\0') {
            fprintf(stderr, "unknown option: %s\n", a);
            usage(argv[0]);
            return 1;
        } else if (merge) {
            if (n_merge >= MAX_PARTS) {
                fprintf(stderr, "--merge takes at most %d part files\n", MAX_PARTS);
                return 1;
            }
            snprintf(merge_files[n_merge++], 512, "%s", a);
        } else if (!have_n) {
            if (!parse_digits(a, &n)) {
                fprintf(stderr, "not a digit count: %s\n", a);
                return 1;
            }
            have_n = true;
        } else {
            fprintf(stderr, "unexpected argument: %s\n", a);
            usage(argv[0]);
            return 1;
        }
    }

#ifdef _OPENMP
    // Before anything reads omp_get_max_threads() -- print_sysinfo reports it and
    // bs_chudnovsky sizes par_depth from it. Same effect as OMP_NUM_THREADS.
    if (threads > 0) omp_set_num_threads(threads);
#else
    if (threads > 0)
        fprintf(stderr, "note: built without OpenMP, ignoring -t\n");
#endif

#ifdef _OPENMP
    g_threads = omp_get_max_threads();
#endif
#ifdef _WIN32
    g_progress_on = !no_progress && _isatty(_fileno(stderr));
#else
    g_progress_on = !no_progress && isatty(fileno(stderr));
#endif

    // --convert: no computation, just binary file -> decimal text.
    if (convert[0] != '\0') {
        mpz_t x;
        mpz_init(x);
        unsigned long digits = 0;
        find_in_out_dir(convert, sizeof convert);
        if (!read_pi_binary(convert, x, &digits)) return 1;
        RunWatch watch;
        char tb[64], cb[32];
        if (print || !hex) {                       // decimal unless only --hex was asked for
            into_out_dir(filename, sizeof filename);
            FILE *f = fopen(filename, "w");
            if (!f) { perror(filename); return 1; }
            auto so = std::chrono::steady_clock::now();
            write_pi(f, x, digits);
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - so).count();
            if (fclose(f) != 0) { perror(filename); return 1; }
            format_secs(tb, sizeof tb, t);
            say("convert:          %s  (%s digits, %s -> %s)\n", tb, fmt_count(cb, sizeof cb, digits), convert, filename);
        }
        if (hex) {
            into_out_dir(hexname, sizeof hexname);
            FILE *f = fopen(hexname, "w");
            if (!f) { perror(hexname); return 1; }
            auto so = std::chrono::steady_clock::now();
            unsigned long m = write_pi_hex(f, x, digits);
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - so).count();
            bool ok = fclose(f) == 0;
            progress_done();
            if (!ok) { perror(hexname); return 1; }
            if (m == 0) { fprintf(stderr, "%s: too few digits for hex output\n", hexname); return 1; }
            format_secs(tb, sizeof tb, t);
            say("convert to hex:   %s  (%s hex digits, %s -> %s)\n", tb, fmt_count(cb, sizeof cb, m), convert, hexname);
        }
        mpz_clear(x);
        return 0;
    }

    if (bench) {
        if (part || merge || print || binary || hex || convert[0] != '\0') {
            fprintf(stderr, "--bench runs on its own (optionally with a digit count and -t)\n");
            return 1;
        }
        if (!have_n) { n = 50000000UL; have_n = true; }
    }
    if (part && (merge || print || binary || hex || !have_n)) {
        fprintf(stderr, !have_n ? "--part needs the digit count of the whole run, e.g. 1G --part 0-50\n"
                : merge ? "--part and --merge are separate steps\n"
                : "a part holds no digits yet: write them with -o / -b / -x on the --merge step\n");
        return 1;
    }
    if (merge) {
        if (have_n || n_merge < 1) {
            fprintf(stderr, have_n ? "--merge takes the digit count from the part files; list it last, "
                    "after the other options\n" : "--merge needs the part files to join\n");
            return 1;
        }
        if (!plan_merge(merge_files, n_merge, merge_order, &n)) return 1;
        have_n = true;
    }

    // No digit count on the command line -> the original interactive path.
    if (!have_n) {
        printf("Number of digits: ");
        fflush(stdout);
        if (scanf("%lu", &n) != 1) { return 1; }
        // finish n's line, so later questions (file name, engine) read a fresh one
        int c;
        while ((c = getchar()) != '\n' && c != EOF) {}

        // if -p, the next stdin line is the output filename (blank = default pi.txt)
        if (print && !have_file) {
            printf("File name (empty for pi.txt): ");
            fflush(stdout);
            char line[512];
            if (fgets(line, sizeof line, stdin)) {
                size_t len = strlen(line);
                while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
                    line[--len] = '\0';                      // trim newline / CR
                if (len > 0)
                    memcpy(filename, line, len + 1);
            }
        }
    }

    if (print)  into_out_dir(filename, sizeof filename);
    if (binary) into_out_dir(binname, sizeof binname);
    if (hex)    into_out_dir(hexname, sizeof hexname);
    if (part)   into_out_dir(partname, sizeof partname);

    if (!quiet) print_sysinfo();
    // A part needs memory in proportion to its share of the terms.
    unsigned long mem_digits = part ? (unsigned long)((double)n * (part_to - part_from) / 100.0) + 1 : n;
    double bench_ram = 0.0, bench_swap = 0.0;
    mem_free_bytes(&bench_ram, &bench_swap);
    choose_engine(mem_digits, g_threads, force_engine, hints, quiet);
#ifdef USE_FLINT
    if (g_flint_final || g_gmp_top < GMP_WHOLE_TREE) {
        // Size FLINT's worker pool to match. This only creates the pool: each
        // product still asks for its own share (see big_mul).
        flint_set_num_threads(g_threads);
        _flint_set_num_workers(0);
    }
#endif
    char nbuf[32];
    fmt_count(nbuf, sizeof nbuf, n);
    if (!quiet && bench) {
        printf("Run:              benchmark, every mix at %s digits\n", nbuf);
    } else if (!quiet && part) {
        printf("Run:              part %g-%g%% of a %s-digit run -> %s\n", part_from, part_to, nbuf, partname);
    } else if (!quiet && merge) {
        printf("Run:              %s digits from %d part file%s%s%s%s%s%s%s\n", nbuf, n_merge, n_merge == 1 ? "" : "s",
               print ? " -> " : "", print ? filename : "",
               binary ? " -> " : "", binary ? binname : "",
               hex ? " -> " : "", hex ? hexname : "");
    } else if (!quiet) {
        printf("Run:              %s digits%s%s%s%s%s%s\n", nbuf,
               print ? " -> " : "", print ? filename : "",
               binary ? " -> " : "", binary ? binname : "",
               hex ? " -> " : "", hex ? hexname : "");
    }
    if (merge) printf("%s", g_merge_report);
    if (!quiet || (merge && g_merge_report_len > 0)) printf("\n");

    // 640320^3 / 24, shared constant used by bs (640320^3 = 262537412640768000 is
    // divisible by 24). set_str, not set_ui: it exceeds a 32-bit unsigned long.
    mpz_init_set_str(C3_24, "10939058860032000", 10);

    mpz_t pi_bs;
    mpz_init(pi_bs);

    typedef std::chrono::steady_clock clock;
    typedef std::chrono::duration<double> secs;

    char tbuf[64], mbuf[64];
    RunWatch swap_watch;

    if (bench) {
        // Everything planner.py needs to know about this machine, measured
        // rather than assumed: the time and peak memory of each mix (their
        // ratios depend on core count and memory speed), and how time grows
        // with size. Keep the BENCH line's fields in step with planner.py.
        int first_mix = MIX_GMP, last_mix = MIX_GMP;
        int has_flint = 0;
#ifdef USE_FLINT
        has_flint = 1;
        first_mix = 0;
        flint_set_num_threads(g_threads);
        _flint_set_num_workers(0);
#endif
        double total_ram = 0.0;
#ifndef _WIN32
        {
            char buf[64];
            if (proc_field("/proc/meminfo", "MemTotal", buf, sizeof buf)) total_ram = atof(buf) * 1024.0;
        }
#endif
        double mhz = 0.0;
#ifdef __linux__
        {
            char buf[64];
            if (proc_field("/proc/cpuinfo", "cpu MHz", buf, sizeof buf)) mhz = atof(buf);
        }
#endif
        int avx2 = 0, avx512 = 0;
#if defined(__x86_64__) && defined(__GNUC__)
        avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
        avx512 = __builtin_cpu_supports("avx512f") ? 1 : 0;
#endif
        double bw1 = bench_membw(1), bwn = bench_membw(g_threads);
        say("memory bandwidth: %.1f GB/s on one thread, %.1f GB/s on %d\n", bw1, bwn, g_threads);

        // Half size first: it warms the CPU up from idle and gives the growth
        // of time with size (the exponent planner.py extrapolates with).
        unsigned long half = n / 2 > 0 ? n / 2 : 1;
        choose_engine(half, g_threads, 1 + first_mix, -1, true);
        bench_reset_peak();
        auto sb = clock::now();
        bs_chudnovsky(pi_bs, half);
        double t_half = secs(clock::now() - sb).count();
        double m_half = bench_peak_gib();
        format_secs(tbuf, sizeof tbuf, t_half);
        char hbuf[32];
        say("warm-up:          %s  (%s digits, mix %d)\n\n", tbuf, fmt_count(hbuf, sizeof hbuf, half), first_mix);

        double t_mix[N_MIXES], m_mix[N_MIXES];
        for (int m = 0; m < N_MIXES; ++m) t_mix[m] = m_mix[m] = 0.0;
        for (int m = first_mix; m <= last_mix; ++m) {
            choose_engine(n, g_threads, 1 + m, -1, true);
            mpz_set_ui(pi_bs, 0);
            mpz_realloc2(pi_bs, 1);                   // the last result is not this run's memory
            bench_reset_peak();
            sb = clock::now();
            bs_chudnovsky(pi_bs, n);
            t_mix[m] = secs(clock::now() - sb).count();
            m_mix[m] = bench_peak_gib();
            say("mix %d  %-48s %8.2f s  %6.2f GiB\n", m, MIXES[m].name, t_mix[m], m_mix[m]);
        }

        // A split at this size, so planner.py knows what a part and a merge
        // cost on this machine relative to its whole runs: the two halves as
        // parts (the first carries P, the last does not), then the merge on
        // each mix that changes it (the fastest, root on GMP, all GMP).
        double t_pa = 0, m_pa = 0, t_pb = 0, m_pb = 0, t_mg[N_MIXES], m_mg[N_MIXES];
        for (int m = 0; m < N_MIXES; ++m) t_mg[m] = m_mg[m] = 0.0;
        static char bparts[2][512];
        snprintf(bparts[0], 512, ".bench-part-a.bin");
        snprintf(bparts[1], 512, ".bench-part-b.bin");
        into_out_dir(bparts[0], 512);
        into_out_dir(bparts[1], 512);
        g_bench_quiet = true;
        mpz_set_ui(pi_bs, 0);
        mpz_realloc2(pi_bs, 1);
        choose_engine(half, g_threads, 1 + first_mix, -1, true);
        bench_reset_peak();
        sb = clock::now();
        bool split_ok = compute_part(n, 0.0, 50.0, bparts[0]);
        t_pa = secs(clock::now() - sb).count();
        m_pa = bench_peak_gib();
        bench_reset_peak();
        sb = clock::now();
        split_ok = split_ok && compute_part(n, 50.0, 100.0, bparts[1]);
        t_pb = secs(clock::now() - sb).count();
        m_pb = bench_peak_gib();
        if (split_ok) {
            say("part 0-50%%   (mix %d, carries P)                         %8.2f s  %6.2f GiB\n", first_mix, t_pa, m_pa);
            say("part 50-100%% (mix %d)                                    %8.2f s  %6.2f GiB\n", first_mix, t_pb, m_pb);
            const int merge_mixes[3] = {first_mix, 2, MIX_GMP};
            for (int k = 0; k < 3 && split_ok; ++k) {
                int m = merge_mixes[k];
                if (m < first_mix || t_mg[m] > 0.0) continue;
                int order[2];
                unsigned long dn = 0;
                choose_engine(n, g_threads, 1 + m, -1, true);
                split_ok = plan_merge(bparts, 2, order, &dn);
                if (!split_ok) break;
                mpz_set_ui(pi_bs, 0);
                mpz_realloc2(pi_bs, 1);
                bench_reset_peak();
                sb = clock::now();
                split_ok = merge_parts(pi_bs, dn, bparts, order, 2);
                t_mg[m] = secs(clock::now() - sb).count();
                m_mg[m] = bench_peak_gib();
                if (split_ok) say("merge of the two (mix %d)                                %8.2f s  %6.2f GiB\n", m, t_mg[m], m_mg[m]);
            }
        }
        remove(bparts[0]);
        remove(bparts[1]);
        g_bench_quiet = false;
        progress_done();
        if (!split_ok) fprintf(stderr, "note: the split part of the benchmark failed; its fields are left out\n");

        char line[1024];
        int len = snprintf(line, sizeof line,
               "BENCH v=3 digits=%lu threads=%d ram_gib=%.1f ram_total_gib=%.1f swap_gib=%.1f flint=%d "
               "mhz=%.0f avx2=%d avx512=%d membw1_gbs=%.1f membw_gbs=%.1f half=%.3f halfm=%.3f",
               n, g_threads, bench_ram / 1073741824.0, total_ram / 1073741824.0, bench_swap / 1073741824.0,
               has_flint, mhz, avx2, avx512, bw1, bwn, t_half, m_half);
        for (int m = first_mix; m <= last_mix && len < (int)sizeof line - 40; ++m)
            len += snprintf(line + len, sizeof line - len, " t%d=%.3f m%d=%.3f", m, t_mix[m], m, m_mix[m]);
        if (split_ok) {
            len += snprintf(line + len, sizeof line - len, " pa=%.3f pam=%.3f pb=%.3f pbm=%.3f", t_pa, m_pa, t_pb, m_pb);
            for (int m = first_mix; m <= last_mix && len < (int)sizeof line - 40; ++m)
                if (t_mg[m] > 0.0)
                    len += snprintf(line + len, sizeof line - len, " g%d=%.3f g%dm=%.3f", m, t_mg[m], m, m_mg[m]);
        }
        printf("\n%s\n", line);

        // The same line as a small file named after this machine, so it can be
        // copied to the planning computer instead of pasted: planner.py takes
        // either. Plain text on purpose -- it is 300 bytes, readable, and
        // survives any way of moving it.
        char host[64] = "device";
        if (FILE *hf = fopen("/proc/sys/kernel/hostname", "r")) {
            if (fgets(host, sizeof host, hf)) {
                for (char *c = host; *c; ++c)
                    if (!((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9') || *c == '-'))
                        *c = (*c == '\n' || *c == '\r') ? '\0' : '_';
            }
            fclose(hf);
            if (host[0] == '\0') snprintf(host, sizeof host, "device");
        }
        if (g_bench_swap_kb >= 1024)
            printf("WARNING: up to %.0f MiB of the benchmark was in swap, so its times are too slow.\n"
                   "         Close other programs and run it again.\n", g_bench_swap_kb / 1024.0);
        char benchname[512];
        snprintf(benchname, sizeof benchname, "bench-%s.txt", host);
        into_out_dir(benchname, sizeof benchname);
        if (FILE *bf = fopen(benchname, "w")) {
            fprintf(bf, "%s\n", line);
            fclose(bf);
            printf("saved to %s (give planner.py this file or the line above)\n", benchname);
        }
        return 0;
    }

    if (part) {
        bool ok = compute_part(n, part_from, part_to, partname);
        double peak_part = peak_rss_mb();
        if (ok && peak_part > 0.0) {
            format_mem(mbuf, sizeof mbuf, peak_part);
            say("peak memory:      %s\n", mbuf);
        }
        if (ok) print_swap(swap_watch);
        return ok ? 0 : 1;
    }

    auto s = clock::now();
    if (merge) {
        if (!merge_parts(pi_bs, n, merge_files, merge_order, n_merge)) return 1;
    } else {
        bs_chudnovsky(pi_bs, n);
    }
    double t_bs = secs(clock::now() - s).count();
    // Sampled here, before write_pi allocates, so the two phases can be told
    // apart: this is the tree's high-water mark, which is what sets the ceiling.
    double peak_bs = peak_rss_mb();
    format_secs(tbuf, sizeof tbuf, t_bs);
    say(merge ? "merge and finish: %s\n" : "binary splitting: %s\n", tbuf);
    double t_all = t_bs;

    if (print) {
        // pi_bs is the integer "3" followed by n decimals; split off the
        // fractional part (zero-padded) and write "3.<digits>" to pi.txt.
        FILE *f = fopen(filename, "w");
        if (!f) {
            perror(filename);
        } else {
            auto so = clock::now();
            write_pi(f, pi_bs, n);
            fclose(f);
            double t_out = secs(clock::now() - so).count();
            t_all += t_out;
            format_secs(tbuf, sizeof tbuf, t_out);
            say("text output:      %s  (%s)\n", tbuf, filename);
        }
    }

    if (binary) {
        FILE *f = fopen(binname, "wb");
        if (!f) {
            perror(binname);
        } else {
            auto so = clock::now();
            progress_phase("writing file");
            bool ok = write_pi_binary(f, pi_bs, n);
            ok = (fclose(f) == 0) && ok;
            double t_out = secs(clock::now() - so).count();
            t_all += t_out;
            format_secs(tbuf, sizeof tbuf, t_out);
            progress_done();
            if (ok)
                say("binary output:    %s  (%s)\n", tbuf, binname);
            else
                fprintf(stderr, "%s: write failed\n", binname);
        }
    }

    if (hex) {
        FILE *f = fopen(hexname, "w");
        if (!f) {
            perror(hexname);
        } else {
            auto so = clock::now();
            unsigned long m = write_pi_hex(f, pi_bs, n);
            bool ok = (fclose(f) == 0) && m > 0;
            double t_out = secs(clock::now() - so).count();
            t_all += t_out;
            format_secs(tbuf, sizeof tbuf, t_out);
            progress_done();
            char cb[32];
            if (ok)
                say("hex output:       %s  (%s, %s hex digits)\n", tbuf, hexname, fmt_count(cb, sizeof cb, m));
            else
                fprintf(stderr, "%s: %s\n", hexname, m ? "write failed" : "too few digits for hex output");
        }
    }

    if (print || binary || hex) {
        format_secs(tbuf, sizeof tbuf, t_all);
        say("total:            %s\n", tbuf);
    }

    // Peak RSS, and whether output pushed past what the tree already held.
    double peak = peak_rss_mb();
    if (peak > 0.0) {
        format_mem(mbuf, sizeof mbuf, peak);
        say("peak memory:      %s", mbuf);
        if ((print || binary || hex) && peak > peak_bs * 1.01) {
            format_mem(tbuf, sizeof tbuf, peak_bs);
            printf("  (%s in binary splitting, rest is output)", tbuf);
        }
        printf("\n");
    }
    print_swap(swap_watch);

    mpz_clear(pi_bs);
    mpz_clear(C3_24);
    return 0;
}