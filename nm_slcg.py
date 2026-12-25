"""
NM-SLCG: A Deterministic Memetic Algorithm Coupling Linear Congruential
Generator with Nelder-Mead Descent.

Reference implementation for the paper.  This is the fast version: it is
numerically identical to the scripts that produced every published number, and
reproduces all 56 of them bit for bit, but it is several times quicker.

-----------------------------------------------------------------------------
WHAT THE ALGORITHM IS, IN ONE PARAGRAPH
-----------------------------------------------------------------------------
The map  T(x) = (2x + 1) mod (2^n + 1)  (Definition 1, Equation 1) breaks the
state space into short disjoint cycles.  Scanning one representative per cycle
evaluates every grid point at most once and costs only bit shifts.  Each cycle
hands Nelder-Mead a free, full-rank starting simplex (Coupling I, Section 4.1).
The encoding is invertible, so a point the descent refines maps back to the
representative of a unique cycle, and the descent can therefore redirect the
scan (Coupling II, Section 4.2).  The two components have error floors in
different directions and each removes the other's (Coupling III, Section 4.3).

-----------------------------------------------------------------------------
MAP FROM THE PAPER TO THIS FILE
-----------------------------------------------------------------------------
    Paper                                              Here
    ---------------------------------------------------------------------
    Equation (1), Definition 1   T(x) = (2x+1) mod m    step()
    Proposition 1 (shift form)                          step(), decode_orbit()
    Definition 2 (valid generator), Theorem 2 (a_max)   geometry()["ALPHA"]
    Algorithm 1  IsGenerator                            is_generator()
    Definition 3 (encoding Phi, inverse Psi), Eq. (3)   decode_orbit(), encode()
    Corollary 2 (opposite states)                       cycle_minimum()
    Algorithm 2  FullRankSimplex                        full_rank_simplex()
    Theorem 3    routing map pi                         routing_map()
    Algorithm 3  NM-SLCG (the main loop)                  run_once()
    Table 2      settings                               geometry(), run_once()
    Section 4    Nelder-Mead with Gao-Han coefficients  nelder_mead()

-----------------------------------------------------------------------------
SETTINGS (Table 2 of the paper) -- identical for all 56 functions
-----------------------------------------------------------------------------
    b_j      bits per variable        10, and 11 for the last         SEG_LEN
    n        state width              10d + 1                         L
    a, c     map constants            2, 1                            step()
    alpha_0  start state              0                               start=0
    a_max    scan bound, Theorem 2    (4/3)(4^((n-3)/2) - 1)          ALPHA
    delta    small step               2 (Proposition 2)               small_step=2
    Delta    large step               sum_{j=2..d} 2^(10(j-1))        big_step
    E_max    exploitation cap         5                               max_exploit=5
    A        descent allowance        1600 evaluations                DESCENT_ALLOWANCE
    theta    rank tolerance           1e-30                           RANK_TOL
    -        collapse test            1e-4 (max_i ||x_i - x_1||_inf)  COLLAPSE_TOL
    B_pol    polish reserve           min(200d, B/4)                  run_once()

No random numbers are drawn anywhere in this file.  Given the same objective,
box, budget and start state, the result is bit-for-bit repeatable.

-----------------------------------------------------------------------------
WHY SOME CODE LOOKS ODD (do not "tidy" these -- they change the numbers)
-----------------------------------------------------------------------------
  * cycle_minimum() returns the SUCCESSOR of the start state when the orbit is
    short, instead of the true minimum.  Short orbits are therefore never
    scanned, which is exactly what Definition 2 asks for (only cycles of full
    length 2n are valid), and it is what the original scripts do.
  * The decoding keeps the floating-point order  LOWER + ((UPPER-LOWER)/MASK)*s.
    Any algebraically equal rearrangement changes the last bits of every point.
  * Nelder-Mead evaluates a CLIPPED trial point but stores the raw one.
  * The shrink loop runs over range(1, dim + 1).
  * The best vertex is chosen with argsort, not argmin, because ties decide
    which cycle is scanned next.
"""

import numpy as np
from scipy.optimize import minimize

INF = float("inf")

# --- Table 2 constants that never vary -------------------------------------
DESCENT_ALLOWANCE = 1600      # A: evaluations allowed to one inner descent
RANK_TOL = 1e-30              # theta: Algorithm 2's rank tolerance
COLLAPSE_TOL = 1e-4           # the inner descent stops when the simplex collapses


# ===========================================================================
# 1.  GEOMETRY OF THE STATE SPACE  (Section 3.1, Definition 3, Theorem 2)
# ===========================================================================

def geometry(D):
    """Everything about the register layout for a d = D dimensional box.

    Section 3.1: variable j gets b_j bits, with b_j = 10 for j < d and
    b_d = 11, so the state width is n = sum_j b_j = 10d + 1, which is odd.
    """
    seg_len = [10] * (D - 1) + [11]          # b_1 ... b_d
    shifts, shift = [], 0
    for b in seg_len:
        shifts.append(shift)                 # where segment j starts in the word
        shift += b
    L = sum(seg_len)                         # n = 10d + 1

    # Theorem 2: the largest valid generator of an odd-width register is
    #     a_max = (4/3) * (4^((n-3)/2) - 1),
    # so only about one sixth of the integer range has to be scanned.
    x = int((L - 3) / 2)
    alpha = int((((4 ** x) - 1) * 4) // 3)

    # Delta, the large step of Table 2: sum_{j=2..d} 2^(10(j-1)).  It changes a
    # high segment, so it lands in a region unrelated to the current one.
    big_step = 0
    for i in range(1, D):
        big_step |= 1 << shifts[i]

    return dict(D=D, SEG_LEN=seg_len, SHIFT=shifts,
                SEG_MASK=np.array([(1 << b) - 1 for b in seg_len]),
                L=L, MASK=(1 << L) - 1, TOP=L - 1, CYCLE=2 * L, ALPHA=alpha,
                big_step=big_step)


def step(p, mask, top):
    """One application of T, in the shift form of Proposition 1.

    T shifts the word left by one bit and appends the complement of the bit
    that left.  That is one shift, one mask and one lookup -- no big-integer
    multiplication, no modulo.

    This is the readable reference form.  The two hot loops below
    (is_generator, cycle_minimum) inline this same expression rather than call
    it, because they run millions of times per experiment.
    """
    return ((p << 1) & mask) | (1 - (p >> top))


# ===========================================================================
# 2.  CYCLES AND GENERATORS  (Section 3.4, Algorithm 1)
# ===========================================================================

def is_generator(point, mask, top, L):
    """Algorithm 1 (IsGenerator): True exactly when `point` is a valid generator.

    A generator is the smallest element of its cycle (Definition 2), and it is
    valid only if the cycle has full length 2n, because the scan evaluates 2n
    consecutive states and a shorter cycle would revisit points.

    The paper's Algorithm 1 walks all 2n - 1 successors.  This version walks
    only n - 1 of them and exits at the first state that rules the candidate
    out, which is equivalent by Corollary 2: T^n(x) = 2^n - 1 - x inverts every
    bit, so the second half of an orbit is the complement of the first.  A
    successor above `mask - point` therefore has a complement below `point`.
    """
    if point >> top:
        return False                         # the complement of point is smaller
    ceiling = mask - point                   # Corollary 2: NOT point
    p = point
    for _ in range(L - 1):
        p = ((p << 1) & mask) | (1 - (p >> top))
        if p < point or p > ceiling:
            return False                     # some state of the cycle is smaller
        if p == point:
            return False                     # short orbit: not a valid generator
    return True


def cycle_minimum(point, mask, top, L):
    """The smallest state of the cycle through `point` (its generator).

    Same half-orbit trick as is_generator: the minimum over the whole cycle is
    min(lowest seen, NOT highest seen).

    Short orbits: the original scripts return the SUCCESSOR of the start state
    rather than the minimum.  That value then fails is_generator, so short
    cycles are skipped.  Kept deliberately -- it is what produced the published
    numbers, and it agrees with Definition 2.
    """
    p = point
    lowest = highest = point
    for _ in range(L - 1):
        p = ((p << 1) & mask) | (1 - (p >> top))
        if p == point:
            return ((p << 1) & mask) | (1 - (p >> top))   # short orbit
        if p < lowest:
            lowest = p
        elif p > highest:
            highest = p
    return min(lowest, mask - highest)


# ===========================================================================
# 3.  ENCODING  (Definition 3, Equation 3)
# ===========================================================================

def decode_orbit(point, geo, lower, scale):
    """Decode a whole cycle at once: Phi(T^t(point)) for t = 0 .. 2n-1.

    Equation (3) splits the state into segments S_1 ... S_d and maps segment j
    to  L_j + S_j/(2^b_j - 1) * (U_j - L_j).

    Doing the 2n states one at a time would mean 2n big-integer decodings.  By
    Proposition 1 the successor is a one-bit left shift with the complement of
    the departing bit appended, so the 2n states are sliding windows over the
    bit stream  bits(p) , NOT bits(p) , bits(p)  (Corollary 2 gives the middle
    block).  One pass over that stream yields every state's segments.

    The arithmetic is kept as  lower + scale * grid  with
    scale = (UPPER - LOWER) / SEG_MASK, precomputed once, because changing the
    order of these operations changes the last bits of every decoded point.
    """
    L, span = geo["L"], geo["CYCLE"]
    n_bytes = (L + 7) // 8
    raw = np.frombuffer(point.to_bytes(n_bytes, "big"), dtype=np.uint8)
    bits = np.unpackbits(raw)[n_bytes * 8 - L:].astype(np.int64)
    stream = np.concatenate((bits, 1 - bits, bits))
    grid = np.empty((span, geo["D"]), dtype=np.int64)
    for i in range(geo["D"]):
        base = geo["TOP"] - geo["SHIFT"][i]
        column = stream[base:base + span].copy()
        for bit in range(1, geo["SEG_LEN"][i]):
            start = base - bit
            column += stream[start:start + span] << bit
        grid[:, i] = column
    return lower + scale * grid


def encode(x, LOWER, UPPER, SEG_LEN, SEG_MASK):
    """Psi: the inverse of Phi on the box (Definition 3).

    Rounds each coordinate to the nearest grid node and packs the segments back
    into one state.  This is what makes the feedback path of Theorem 3
    possible: it costs O(n) and no function evaluations.
    """
    x = np.clip(x, LOWER, UPPER)
    point, shift = 0, 0
    for i in range(len(SEG_LEN)):
        seg = int(round((x[i] - LOWER[i]) / (UPPER[i] - LOWER[i]) * int(SEG_MASK[i])))
        seg = max(0, min(int(SEG_MASK[i]), seg))
        point |= (seg << shift)
        shift += SEG_LEN[i]
    return point


def routing_map(x, geo, LOWER, UPPER):
    """Theorem 3, the routing map  pi(x) = min C(Psi(clip(x))).

    Sends an arbitrary point of R^d to the generator of the cycle that contains
    the grid point nearest to it.  Total, evaluation-free, and at most 2n-1
    applications of T.  This is the one operation a low-discrepancy sequence
    cannot provide, and it is what turns the method from a multi-start into a
    feedback loop (Section 4.2).
    """
    state = encode(x, LOWER, UPPER, geo["SEG_LEN"], geo["SEG_MASK"])
    return cycle_minimum(state, geo["MASK"], geo["TOP"], geo["L"])


# ===========================================================================
# 4.  THE BUDGET  (Section 6, "Fairness")
# ===========================================================================

class Objective:
    """One evaluation counter with a hard cap.

    Every method in the study is stopped by a counter like this one, so no
    method's own stopping rule can buy it extra evaluations.  `best` is the
    best value EVER evaluated, which is what the paper reports.
    """
    __slots__ = ("func", "max_fes", "fes", "best")

    def __init__(self, func, max_fes):
        self.func, self.max_fes, self.fes, self.best = func, max_fes, 0, INF

    def __call__(self, x):
        if self.fes >= self.max_fes:
            return INF                       # budget spent: refuse, do not count
        self.fes += 1
        value = self.func(x)
        if value < self.best:
            self.best = value
        return value


# ===========================================================================
# 5.  COUPLING I: A FREE SIMPLEX FROM EACH CYCLE  (Section 4.1, Algorithm 2)
# ===========================================================================

def full_rank_simplex(cycle_points, dim, tol=RANK_TOL):
    """Algorithm 2 (FullRankSimplex): d+1 vertices from one scanned cycle.

    By Proposition 4 a cycle is centrally symmetric about the centre of the
    box, so its 2n points spread over the whole box rather than along one axis.
    Sorting them by objective value and accepting them greedily by Gram-Schmidt
    gives an affinely independent starting simplex whose first vertex is the
    best point of the cycle.

    Proposition 5: this costs ZERO function evaluations -- every point was
    already evaluated by the scan.  It also returns the achieved rank rather
    than assuming full rank (Observation 1 found rank d in all 7500 cycles
    tested, but the check is real, not decorative).

    `cycle_points` must already be sorted by value, best first.
    """
    f0, x0, _ = cycle_points[0]
    x0 = np.asarray(x0, dtype=float)
    pts, fs = [x0], [f0]
    basis = []
    for f, x, _ in cycle_points[1:]:
        if len(basis) == dim:
            break
        d = np.asarray(x, dtype=float) - x0
        n0 = np.linalg.norm(d)
        if n0 == 0.0:
            continue
        r = d.copy()
        for b in basis:                      # remove the span of earlier directions
            r -= np.dot(r, b) * b
        if np.linalg.norm(r) / n0 > tol:     # relative residual: theta of Table 2
            basis.append(r / np.linalg.norm(r))
            pts.append(np.asarray(x, dtype=float))
            fs.append(f)
    return pts, fs, len(basis)


# ===========================================================================
# 6.  THE LOCAL REFINER  (Section 4, Equation 4)
# ===========================================================================

def nelder_mead(obj, initial_simplex, initial_f, lower, upper,
                max_evals=DESCENT_ALLOWANCE, coefficients="adaptive"):
    """Nelder-Mead, used unchanged, starting from a simplex the scan supplied.

    coefficients:
      "adaptive"  the Gao-Han values of Equation (4), used on the CEC suites:
                    alpha_r = 1,  gamma = 1 + 2/d,
                    rho     = 3/4 - 1/(2d),  sigma = 1 - 1/d
      "standard"  the classical (1, 2, 1/2, 1/2), used on the classical suite.

    Two details are deliberate and must not be "fixed":
      * a trial point is CLIPPED for evaluation but stored unclipped, so the
        simplex may reach outside the box while every evaluation is inside it;
      * the shrink loop runs over range(1, dim + 1).
    At the end the simplex is clipped and every vertex re-evaluated, so the
    value returned always belongs to a point inside the box.
    """
    simplex = np.array(initial_simplex, dtype=float)
    f_vals = np.array(initial_f, dtype=float)
    dim = simplex.shape[1]
    rows = simplex.shape[0] - 1
    if coefficients == "standard":
        alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    else:                                    # Equation (4), Gao and Han
        alpha = 1.0
        gamma = 1.0 + 2.0 / dim
        rho = 0.75 - 1.0 / (2.0 * dim)
        sigma = 1.0 - 1.0 / dim
    evals = 0
    minimum, maximum, add_reduce = np.minimum, np.maximum, np.add.reduce

    def evaluate(x):
        nonlocal evals
        if obj.fes >= obj.max_fes:
            return INF
        evals += 1
        return obj(minimum(maximum(x, lower), upper))   # clip only for the call

    while evals < max_evals and obj.fes < obj.max_fes:
        order = np.argsort(f_vals)
        simplex = simplex[order]
        f_vals = f_vals[order]
        f_best = f_vals[0]
        f_second_worst = f_vals[-2]
        x_worst, f_worst = simplex[-1], f_vals[-1]
        if np.max(np.abs(simplex[1:] - simplex[0])) < COLLAPSE_TOL:
            break                            # the collapse test of Table 2
        x_centroid = add_reduce(simplex[:-1], axis=0) / rows

        x_r = x_centroid + alpha * (x_centroid - x_worst)        # reflect
        f_r = evaluate(x_r)
        if evals >= max_evals: break
        if f_best <= f_r < f_second_worst:
            simplex[-1], f_vals[-1] = x_r, f_r
            continue

        if f_r < f_best:                                         # expand
            x_e = x_centroid + gamma * (x_r - x_centroid)
            f_e = evaluate(x_e)
            if evals >= max_evals: break
            if f_e < f_r:
                simplex[-1], f_vals[-1] = x_e, f_e
            else:
                simplex[-1], f_vals[-1] = x_r, f_r
            continue

        if f_r < f_worst:                                        # contract outside
            x_c = x_centroid + rho * (x_r - x_centroid)
            f_c = evaluate(x_c)
            if evals >= max_evals: break
            if f_c <= f_r:
                simplex[-1], f_vals[-1] = x_c, f_c
                continue
        else:                                                    # contract inside
            x_c = x_centroid - rho * (x_centroid - x_worst)
            f_c = evaluate(x_c)
            if evals >= max_evals: break
            if f_c < f_worst:
                simplex[-1], f_vals[-1] = x_c, f_c
                continue

        for i in range(1, dim + 1):                              # shrink
            simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
            f_vals[i] = evaluate(simplex[i])
            if evals >= max_evals: break

    simplex = minimum(maximum(simplex, lower), upper)
    for i in range(0, dim + 1):
        f_vals[i] = evaluate(simplex[i])
    order = np.argsort(f_vals)               # argsort, not argmin: ties matter
    return simplex[order[0]], f_vals[order[0]]


# ===========================================================================
# 7.  THE ALGORITHM  (Algorithm 3, Figure 1)
# ===========================================================================

def run_once(bench, LOWER, UPPER, geo, max_fes, coefficients="adaptive",
             small_step=2, max_exploit=5, start=0):
    """Algorithm 3: one deterministic run of NM-SLCG.

    The loop of Figure 1:

        scan the cycle of alpha  (2n new points, Corollary 3)
              |                                                  Coupling I
              v
        full-rank simplex       (0 evaluations, Algorithm 2)
              |
              v
        Nelder-Mead descent     returns x-dagger
              |                                                  Coupling II
              v
        next generator:  alpha + delta  while the cycle values improve;
                         pi(x-dagger)   if the descent improved (Theorem 3);
                         alpha + Delta  otherwise.

    A closing descent ("polish") is paid from a reserve B_pol = min(200d, B/4)
    held back from the same budget, so the total never exceeds max_fes.

    Returns (best value ever evaluated, evaluations used).
    """
    SEG_MASK = geo["SEG_MASK"]
    MASK, TOP, L, cycle_len = geo["MASK"], geo["TOP"], geo["L"], geo["CYCLE"]
    alpha_max, big_step = geo["ALPHA"], geo["big_step"]
    dim = len(LOWER)
    scale = (UPPER - LOWER) / SEG_MASK       # Equation (3), precomputed once

    # Table 2: B_pol is held back now and released at line 18 of Algorithm 3.
    polish_fes = min(200 * dim, max_fes // 4)
    obj = Objective(bench, max_fes - polish_fes)

    BEST_F = INF                             # incumbent from the scan
    BEST_PT = None
    BEST_F_EXPLOIT = INF                     # incumbent from the descents
    BEST_PT_EXPLOIT = None
    prev_top_simplex_cont = None             # Sigma_prev of Algorithm 3
    prev_top_simplex_f = None
    visited = set()                          # V: each cycle is scanned at most once
    prev_local_f = INF                       # f_prev
    exploit_counter = 0                      # e, capped at E_max
    gen = int(start)                         # alpha, starting at alpha_0 = 0
    guard = 0
    misses = 0
    MAX_MISSES = max(200_000, int(max_fes))

    while obj.fes < obj.max_fes:
        # --- line 3: keep alpha in [0, a_max] and even (Proposition 2) -------
        gen %= (alpha_max + 1)
        if gen % 2 != 0:
            gen += 1

        # --- line 4: skip a cycle already scanned, or an invalid generator ---
        if gen in visited or not is_generator(gen, MASK, TOP, L):
            misses += 1
            if misses > MAX_MISSES:
                break                        # the valid generators are exhausted
            gen += small_step                # delta = 2
            guard += 1
            if guard > 1000:
                gen += big_step              # long run of misses: jump away
            continue
        guard = 0

        # --- line 6: scan the cycle, 2n new points, and sort them ------------
        visited.add(gen)
        grid = decode_orbit(gen, geo, LOWER, scale)
        cycle_points = []
        for k in range(cycle_len):
            if obj.fes >= obj.max_fes: break
            cont = grid[k]
            cycle_points.append((obj(cont), cont, k))
        if not cycle_points:
            break
        cycle_points.sort(key=lambda t: t[0])
        best_local, best_local_cont, _ = cycle_points[0]          # g_alpha

        # --- line 7: the free simplex, and the incumbent --------------------
        top_simplex_cont, top_simplex_f, _ = full_rank_simplex(cycle_points, dim)
        if best_local < BEST_F:
            BEST_F, BEST_PT = best_local, best_local_cont

        if best_local <= prev_local_f and exploit_counter <= max_exploit:
            # --- lines 8-9: EXPLOIT.  The cycle values are still improving,
            # so move to the neighbouring generator; by Lemma 1 the cycles of
            # alpha and alpha + 2 differ by a single power of two at every
            # step, so the delta-steps search the same region.
            gen = gen + small_step
            exploit_counter += 1
        else:
            exploit_counter = 0
            memetic_target = None
            # --- line 11: descend from the PREVIOUS cycle's simplex, which
            # the delta-steps have already found promising.
            if prev_top_simplex_cont is not None and obj.fes < obj.max_fes:
                refined_pt, refined_score = nelder_mead(
                    obj, prev_top_simplex_cont, prev_top_simplex_f,
                    LOWER, UPPER, max_evals=DESCENT_ALLOWANCE,
                    coefficients=coefficients)
                if refined_score < prev_local_f:
                    if refined_score < BEST_F:
                        BEST_F, BEST_PT = refined_score, refined_pt.copy()
                    # --- line 12: ROUTE.  pi(x-dagger), Theorem 3.
                    cand = routing_map(refined_pt, geo, LOWER, UPPER)
                    if cand not in visited and refined_score < BEST_F_EXPLOIT:
                        memetic_target = cand
                    if refined_score < BEST_F_EXPLOIT:
                        BEST_F_EXPLOIT, BEST_PT_EXPLOIT = refined_score, refined_pt.copy()
            if memetic_target is not None:
                gen = memetic_target         # routing: follow the descent
            else:
                gen += big_step              # line 13: EXPLORE, jump by Delta

        # --- line 16 ---------------------------------------------------------
        prev_local_f = best_local
        prev_top_simplex_cont = top_simplex_cont
        prev_top_simplex_f = top_simplex_f

    # --- line 18: the closing polish, paid from the reserve ------------------
    best_overall = min(BEST_F, BEST_F_EXPLOIT)
    if BEST_F > BEST_F_EXPLOIT:
        BEST_PT = BEST_PT_EXPLOIT
    if BEST_PT is not None and polish_fes > 0:
        obj.max_fes = obj.max_fes + polish_fes       # release the reserve
        bounds = [(float(LOWER[i]), float(UPPER[i])) for i in range(dim)]
        result = minimize(obj, BEST_PT, method="Nelder-Mead", bounds=bounds,
                          options={"maxfev": polish_fes, "xatol": 0, "fatol": 0,
                                   "adaptive": True})
        if float(result.fun) < best_overall:
            best_overall = float(result.fun)

    # line 19: the best point evaluated.  obj.best is that value by
    # construction, and it is what every table in the paper reports.
    return obj.best, obj.fes
