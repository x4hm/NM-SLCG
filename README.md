# NM-SLCG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

Reference implementation of

> **NM-SLCG: A Deterministic Memetic Algorithm Coupling Linear Congruential
> Generator with Nelder–Mead Descent**
> Ahmed Qasim Mohammed, Haider Banka, Anamika Singh — submitted to *Mathematics* (MDPI)

NM-SLCG couples the structured linear congruential generator
`T(x) = (2x + 1) mod (2ⁿ + 1)` as the explorer with Nelder–Mead descent as the
exploiter. The coupling is algebraic, not heuristic: a scanned cycle supplies a
full-rank starting simplex at **zero** extra function evaluations, and an
improved descent point is routed back into the generator's state space.

**The algorithm draws no random numbers.** Given the same objective, box,
budget and start state, a run is bit-for-bit repeatable — which is why the
paper reports one run per function instead of thirty.

This repository is self-contained: the algorithm, all four benchmark suites,
and **the official benchmark data**, so a clean machine with Python, NumPy and
SciPy reproduces every published number.

---

## Quick start

```bash
git clone https://github.com/x4hm/NM-SLCG.git
cd NM-SLCG
pip install -r requirements.txt

python run.py --jobs 14          # all 56 functions, ~5 minutes
```

Other ways to call it:

```bash
python run.py                    # all 56, serially (~38 min)
python run.py cec2005            # one suite
python run.py cec2022_d10 F3     # one function
python run.py classical --force  # redo finished functions
```

Each result is compared with the published value and marked:

| mark | meaning |
|---|---|
| `==` | identical to the paper, bit for bit |
| `~` | equal to 10 significant figures |
| `DIFFERS` | anything else |

Results land in `results/<suite>/<func>.json`. Finished functions are skipped
on a re-run, so an interrupted sweep can simply be restarted.

---

## What it reproduces

All 56 functions, at the budgets prescribed by the paper. Timings are for 14
functions in parallel.

| suite | functions | D | MaxFES | solved (error < 10⁻⁸) | time |
|---|---|---|---|---|---|
| `cec2005` | 6 | 10 | 100 000 | 3 | 2 min |
| `classical` | 26 | 2–30, per function | 10 000 × D | 17 | 4 min |
| `cec2022_d10` | 12 | 10 | 200 000 | 4 | 6 min |
| `cec2022_d20` | 12 | 20 | 1 000 000 | 2 | 26 min |
| **total** | **56** | | | **26** | **≈ 5 min with `--jobs 14`** |

`REPRODUCTION.log` is the recorded output of a full sweep: **56 identical, 0
approximate, 0 different.**

Requirements: Python 3.8 or newer, `numpy`, `scipy`. SciPy is needed twice —
to read the CEC2005 `.mat` files, and for the closing polish step.

---

## Layout

```
nm_slcg.py                THE ALGORITHM — the only file you need to read
suites.py                 the four suites, and the official-data check
run.py                    driver and reproduction check
reference_results.json    the 56 published values, for comparison
REPRODUCTION.log          recorded output of a full verified sweep
benchmarks/
    cec2022.py            CEC 2022 F1–F12
    cec2005.py            CEC 2005 CF1–CF6
    classical.py          classical suite F1–F26
    input_data/           42 official CEC2022 files (M_*_D10, M_*_D20,
                          shift_data_*, shuffle_data_*)
    *.mat                 10 official CEC2005 files
```

`run.py` creates `results/` on first use and writes one JSON per function
there. It is not tracked, so a fresh clone really computes the 56 results
instead of finding them already present and skipping them.

---

## Reading the code next to the paper

Every section of `nm_slcg.py` names the result it implements.

| Paper | In `nm_slcg.py` |
|---|---|
| Eq. (1), Definition 1 — the map `T(x) = (2x+1) mod (2ⁿ+1)` | `step()` |
| Proposition 1 — shift form | `step()`, `decode_orbit()` |
| Definition 2, Theorem 2 — largest valid generator `α_max` | `geometry()` |
| **Algorithm 1** `IsGenerator` | `is_generator()` |
| Corollary 2 — opposite states | `cycle_minimum()` |
| Definition 3, Eq. (3) — encoding Φ and its inverse Ψ | `decode_orbit()`, `encode()` |
| Proposition 4 — cycles are centrally symmetric | `full_rank_simplex()` |
| **Algorithm 2** `FullRankSimplex` (Coupling I) | `full_rank_simplex()` |
| **Theorem 3** — routing map π (Coupling II) | `routing_map()` |
| Eq. (4) — Gao–Han adaptive coefficients | `nelder_mead()` |
| **Algorithm 3** — NM-SLCG, Figure 1 | `run_once()` |
| Table 3 — all settings | `geometry()`, module constants, `run_once()` |

The loop of Figure 1, in `run_once()`:

```
scan the cycle of α   →   full-rank simplex   →   Nelder–Mead descent
   (2n new points)         (0 evaluations)            returns x†
        ↑                                                  │
        └──────  α + δ    while the cycle values improve    │
                 π(x†)    if the descent improved (routing) ┘
                 α + Δ    otherwise
```

Line numbers of Algorithm 3 appear as comments inside `run_once()`.

---

## Original data, and why the loader is strict

Both CEC modules **silently fall back to generated shift and rotation data**
when their official files are missing. Such a run looks entirely normal and is
internally consistent, but its numbers mean nothing outside themselves.

`suites.load()` therefore refuses to return a suite unless:

1. every official file **for that suite and that dimension** is present — the
   rotation matrices are per dimension, so `D = 20` needs a different set from
   `D = 10`;
2. no fallback message was printed while probing all of its functions;
3. `f(o*) == F*` for every function, where `o*` is the optimum location read
   from the official shift data and `F*` the published optimum value.

If any of it fails you get a `DataError` naming the missing files, not a quiet
wrong answer.

---

## Determinism, and the one exception

The one exception is **classical F7**, whose *objective* is noisy: its
definition adds `np.random.uniform(0, 1)` to `Σ i·xᵢ⁴`, so evaluating the same
point twice gives different values. No method is deterministic on F7. `run.py`
seeds NumPy with 0 before a classical run — exactly what the published runs
did — so F7 is repeatable here even though the function is not.

**If a value differs from the published one**, the likely cause is the library
build rather than the algorithm. The closing polish calls SciPy's own
Nelder–Mead, whose tie-breaking has changed between SciPy releases; the
scanning loop and the inner descent use no SciPy at all. A difference in the
last few significant figures is this; a difference in the first few is not, and
is worth reporting as an issue.

`requirements.txt` pins the exact versions used for the paper (NumPy 2.5.2,
SciPy 1.16.3, Python 3.13.5).

---

## Things in the code that look wrong and are not

These reproduce the published numbers. Changing any of them changes results.

- **`cycle_minimum()` returns the successor of the start state on a short
  orbit**, not the minimum. The returned value then fails `is_generator`, so
  short cycles are never scanned — which is what Definition 2 asks for, since
  only cycles of full length `2n` are valid.
- **The decoding keeps the floating-point order** `LOWER + ((UPPER−LOWER)/MASK)·s`.
  Any algebraically equal rearrangement changes the last bits of every point.
- **Nelder–Mead evaluates a clipped trial point but stores the raw one**, so
  the simplex may reach outside the box while every evaluation is inside it.
  The simplex is clipped and re-evaluated at the end, so the returned value
  always belongs to a point inside the box.
- **The shrink loop runs over `range(1, dim + 1)`.**
- **`argsort`, not `argmin`**, picks the best vertex — ties decide which cycle
  is scanned next.
- **`is_generator` and `cycle_minimum` walk only half an orbit.** This is not
  an approximation: by Corollary 2, `Tⁿ(x) = 2ⁿ − 1 − x` inverts every bit, so
  the second half of an orbit is the complement of the first.

---

## What is reported

The value reported for every function is **the best value ever evaluated**, and
the error column is `best − f*`:

- **CEC2022** — `f*` is the official `F*` (300, 400, … 2700), read from the
  module's own table.
- **CEC2005** — `f*` is 0 for all six (bias₁ = 0).
- **Classical** — `f*` comes from the table in `suites.py`, where each entry was
  verified by evaluating the function at its textbook optimum location. Two need
  comment: F8 (Schwefel 2.26) is `−418.9829 × D`, and F14 (Michalewicz) is
  tabulated per dimension, because the usual `−0.9985 × D` approximation is not
  accurate enough to use as a reference.

Errors below 10⁻⁸ count as 0, as in Section 6 of the paper.

---

## Citing

Please cite both the paper and this software. `CITATION.cff` is machine
readable — GitHub renders a "Cite this repository" button from it.

```bibtex
@article{mohammed2026nmslcg,
  author  = {Mohammed, Ahmed Qasim and Banka, Haider and Singh, Anamika},
  title   = {{NM-SLCG}: A Deterministic Memetic Algorithm Coupling Linear
             Congruential Generator with {Nelder--Mead} Descent},
  journal = {Mathematics},
  year    = {2026},
  note    = {Manuscript submitted}
}

@software{nmslcg_code,
  author    = {Mohammed, Ahmed Qasim and Banka, Haider and Singh, Anamika},
  title     = {{NM-SLCG}: reference implementation},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://github.com/x4hm/NM-SLCG}
}
```

---

## Licence

The code in this repository is released under the [MIT Licence](LICENSE).

**Third-party benchmark data.** `benchmarks/input_data/` and `benchmarks/*.mat`
hold the official shift, rotation and shuffle data distributed with the CEC 2022
and CEC 2005 single-objective competitions. They are redistributed here
unmodified so that the published results can be reproduced exactly; they remain
the work of their original authors and are not covered by the MIT licence above.
`benchmarks/cec2022.py` and `benchmarks/cec2005.py` are readable rewrites of the
official reference implementations and are credited in their own file headers.
