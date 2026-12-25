"""
The four benchmark suites of the paper (Section 6, Figure 2), with a hard check
that the OFFICIAL data files are the ones actually in use.

    suite          functions   D        MaxFES        Nelder-Mead coefficients
    ------------------------------------------------------------------------
    cec2022_d10    F1 - F12    10         200 000     adaptive (Gao-Han, Eq. 4)
    cec2022_d20    F1 - F12    20       1 000 000     adaptive
    cec2005        F1 - F6     10         100 000     adaptive
    classical      F1 - F26    per func  10 000 x D   standard (1, 2, 1/2, 1/2)

    56 functions in total.  The budgets are the ones the suites prescribe.

-----------------------------------------------------------------------------
WHY THE DATA CHECK MATTERS
-----------------------------------------------------------------------------
Both CEC modules silently fall back to GENERATED shift and rotation data when
their official files are missing.  A run on generated data is internally
consistent and looks completely normal, but its numbers cannot be compared with
anything in the literature -- including the tables in this paper.  `load()`
therefore refuses to return a suite unless

    1. every official file for that suite AND THAT DIMENSION exists
       (the rotation matrices are per dimension: a D = 20 run needs a
       different set of files from a D = 10 one),
    2. no fallback message was printed while probing all of its functions,
    3. f(o*) == F* holds for every function, where o* is the optimum location
       read from the official shift data and F* the published optimum value.

That is the check the paper refers to in Section 6: "Both CEC suites are read
from their official data files, and the loader refuses to run unless
f(o*) = f* holds for every function."

All data ships inside this folder:
    benchmarks/input_data/   CEC2022  M_*_D{10,20}.txt, shift_data_*.txt,
                                      shuffle_data_{6,7,8}_D{10,20}.txt
    benchmarks/*.mat         CEC2005  the ten official .mat files
"""

import contextlib
import importlib
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(HERE, "benchmarks")


SPECS = {
    "cec2022_d10": dict(module="cec2022", funcs=12, dim=10, max_fes=200_000,
                        coefficients="adaptive",
                        label="CEC 2022 bound-constrained F1-F12, D = 10"),
    "cec2022_d20": dict(module="cec2022", funcs=12, dim=20, max_fes=1_000_000,
                        coefficients="adaptive",
                        label="CEC 2022 bound-constrained F1-F12, D = 20"),
    "cec2005":     dict(module="cec2005", funcs=6, dim=10, max_fes=100_000,
                        coefficients="adaptive",
                        label="CEC 2005 novel composition CF1-CF6"),
    "classical":   dict(module="classical", funcs=26, dim=None, fes_per_dim=10_000,
                        coefficients="standard",
                        label="Classical suite F1-F26, each at its usual dimension"),
}


# ---------------------------------------------------------------------------
# Official files, per suite and per dimension
# ---------------------------------------------------------------------------

CEC2005_MAT = [
    "com_func1_data.mat", "com_func2_data.mat", "com_func3_data.mat",
    "hybrid_func1_data.mat", "hybrid_func2_data.mat",
    "com_func1_M_D10.mat", "com_func2_M_D10.mat", "com_func3_M_D10.mat",
    "hybrid_func1_M_D10.mat", "hybrid_func2_M_D10.mat",
]


def cec2022_files(dim):
    """The official CEC2022 files needed at one dimension."""
    names = ["M_%d_D%d.txt" % (k, dim) for k in range(1, 13)]
    names += ["shift_data_%d.txt" % k for k in range(1, 13)]
    names += ["shuffle_data_%d_D%d.txt" % (k, dim) for k in (6, 7, 8)]
    return names


class DataError(RuntimeError):
    """Official benchmark data is missing, so the run would be meaningless."""


# ---------------------------------------------------------------------------
# Optima of the classical suite
#
# The classical module tabulates none, so they are supplied here.  Every entry
# was verified by evaluating the function at its textbook optimum location.
# These are the exact values the published error column was computed against.
# ---------------------------------------------------------------------------

CLASSICAL_OPTIMA = {
    "F1": 0.0,   "F2": 0.0,   "F3": 0.0,   "F4": 0.0,   "F5": 0.0,
    "F6": 0.0,                 # sum(|x + 0.5|^2): minimised at x = -0.5, not 0
    "F7": 0.0,                 # STOCHASTIC, see note below
    "F8": None,                # -418.9829 * D, filled in per dimension
    "F9": 0.0,   "F10": 0.0,  "F11": 0.0,  "F12": 0.0,  "F13": 0.0,
    "F14": None,               # Michalewicz, per dimension, from F14_OPTIMA
    "F15": -1.0,  "F16": -1.0,
    "F17": 0.998003838,        "F18": 0.00030748,
    "F19": -1.0316285,         "F20": 0.397887,
    "F21": 3.0,                "F22": -3.862782,
    "F23": -3.321877,          "F24": -10.153166,
    "F25": -10.402730,         "F26": -10.536136,
}

F14_OPTIMA = {                 # Michalewicz, by dimension
    2: -1.801303410090,   3: -2.760394679976,   4: -3.698857098398,
    5: -4.687658179004,   6: -5.687658178966,  10: -9.660151715075,
    20: -19.637013591508, 30: -29.529571069460,
}

# F7 adds np.random.uniform(0, 1) to sum(i * x_i^4), so evaluating the SAME
# point twice gives different values.  No method is deterministic on F7, this
# one included.  numpy's global seed is set to 0 before a classical run, which
# is what the published runs did, so F7 is repeatable here even though the
# function is not deterministic.
STOCHASTIC_FUNCTIONS = {"F7"}


def classical_optimum(func, dim):
    """f* for a classical-suite function at a given dimension."""
    value = CLASSICAL_OPTIMA[func]
    if func == "F8":
        value = -418.9829 * dim
    elif func == "F14":
        value = F14_OPTIMA.get(dim)
    return 0.0 if value is None else float(value)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _check_files(suite, spec):
    """Raise DataError unless every official file for this suite is present."""
    if spec["module"] == "cec2022":
        data_dir = os.path.join(BENCH_DIR, "input_data")
        needed = cec2022_files(spec["dim"])
    elif spec["module"] == "cec2005":
        data_dir = BENCH_DIR
        needed = CEC2005_MAT
    else:
        return []                        # the classical suite is analytic
    missing = [f for f in needed if not os.path.exists(os.path.join(data_dir, f))]
    if missing:
        raise DataError(
            "%s is missing %d of its %d official data files in\n    %s\n"
            "missing: %s\n"
            "Without them the module generates substitute data, and the results "
            "cannot be compared with the published numbers."
            % (suite, len(missing), len(needed), data_dir, ", ".join(missing)))
    return [os.path.join(data_dir, f) for f in needed]


def load(suite, verbose=True):
    """Return (module, spec) for one suite, or raise DataError.

    `spec` carries the dimension, the budget and the Nelder-Mead coefficient
    set that Section 6 prescribes for that suite.
    """
    if suite not in SPECS:
        raise KeyError("unknown suite %r; choose from %s"
                       % (suite, ", ".join(SPECS)))
    spec = dict(SPECS[suite], name=suite,
                funcs=["F%d" % i for i in range(1, SPECS[suite]["funcs"] + 1)])

    files = _check_files(suite, spec)

    if BENCH_DIR not in sys.path:
        sys.path.insert(0, BENCH_DIR)
    module = importlib.import_module(spec["module"])

    # cec2022 resolves its data directory relative to the WORKING DIRECTORY,
    # so point it at this folder's copy instead.  Setting it here means the
    # code runs correctly from any directory.
    if spec["module"] == "cec2022":
        module.DATA_DIR = os.path.join(BENCH_DIR, "input_data")
        # The module keeps its dimension in a module-level global that
        # getFunctionDetails reports.  It must be set BEFORE any function is
        # touched, or a D = 20 run silently evaluates at D = 10.
        module.DIM = spec["dim"]

    def dim_of(func):
        if spec["dim"] is not None:
            return spec["dim"]
        return int(module.getFunctionDetails(func)[3])

    # Check 2: probe every function and watch for a fallback announcement.
    chatter = io.StringIO()
    with contextlib.redirect_stdout(chatter):
        for f in spec["funcs"]:
            lo, hi = module.getFunctionDetails(f)[1:3]
            getattr(module, f)(np.full(dim_of(f), (float(lo) + float(hi)) / 2.0))
    said = chatter.getvalue()
    if "GENERATED" in said.upper() or "not found" in said:
        raise DataError("%s fell back to generated data during the probe:\n%s"
                        % (suite, said.strip()))

    # Check 3: f(o*) == F* for every function of a CEC suite.
    if spec["module"] != "classical":
        bad = []
        for f in spec["funcs"]:
            loc = module.optimum_location(f, dim_of(f))
            got = float(getattr(module, f)(loc))
            want = float(module.optimum_value(f))
            if abs(got - want) > 1e-6 * max(1.0, abs(want)):
                bad.append("%s: f(o*) = %.10g but F* = %.10g" % (f, got, want))
        if bad:
            raise DataError("optimum check failed for %s:\n  %s"
                            % (suite, "\n  ".join(bad)))

    if verbose:
        print("suite      : %s  (%s)" % (suite, spec["label"]))
        if files:
            print("data       : OFFICIAL, %d files verified in %s"
                  % (len(files), os.path.dirname(files[0])))
            print("optimum    : f(o*) == F* for all %d functions" % len(spec["funcs"]))
        else:
            print("data       : analytic definitions, no external data files")
        if spec["dim"] is not None:
            print("dim/budget : D = %d, MaxFES = %d" % (spec["dim"], spec["max_fes"]))
        else:
            dims = sorted({dim_of(f) for f in spec["funcs"]})
            print("dim/budget : per function, D in %s, MaxFES = %d x D"
                  % (dims, spec["fes_per_dim"]))
        print("simplex    : Nelder-Mead coefficients = %s" % spec["coefficients"])
        sys.stdout.flush()
    return module, spec


def settings(module, spec, func):
    """(objective, LOWER, UPPER, D, MaxFES, f*) for one function of a suite."""
    details = module.getFunctionDetails(func)
    D = spec["dim"] if spec["dim"] is not None else int(details[3])
    max_fes = (spec["max_fes"] if spec["dim"] is not None
               else spec["fes_per_dim"] * D)
    LOWER = np.array([float(details[1])] * D, dtype=float)
    UPPER = np.array([float(details[2])] * D, dtype=float)
    if spec["module"] == "classical":
        fstar = classical_optimum(func, D)
    else:
        fstar = float(module.optimum_value(func))
    return getattr(module, func), LOWER, UPPER, D, max_fes, fstar
