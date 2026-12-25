"""
Run NM-SLCG on the benchmark suites of the paper and compare with the published
numbers.

    python run.py                          all 56 functions (use --jobs to speed up)
    python run.py cec2022_d10              one suite
    python run.py cec2022_d10 F3           one function
    python run.py classical --jobs 8       8 functions at a time

    suites: cec2022_d10  cec2022_d20  cec2005  classical

Every run is deterministic.  The same command on the same machine gives the
same numbers every time, and they are the numbers in the paper: each result is
checked against reference_results.json and marked

    ==      identical to the published value, bit for bit
    ~       equal to 10 significant figures (an unavoidable library difference)
    DIFFERS anything else

Results are written to results/<suite>/<func>.json.  Finished functions are
skipped on a re-run, so an interrupted sweep can simply be restarted; pass
--force to redo them.

HOW LONG IT TAKES  (measured on the published runs, 14 functions in parallel)

    cec2005        6 functions       2 min
    classical     26 functions       4 min
    cec2022_d10   12 functions       6 min
    cec2022_d20   12 functions      26 min     <- 1,000,000 evaluations each
    ------------------------------------------
    all 56                         ~38 min serial, ~5 min with --jobs 14

The budgets are the ones the suites prescribe (Section 6 of the paper); they
are not adjustable, because changing them changes the results.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
REFERENCE = os.path.join(HERE, "reference_results.json")

SUITE_ORDER = ["cec2022_d10", "cec2022_d20", "cec2005", "classical"]


# ===========================================================================
# One function
# ===========================================================================

def run_one(suite, func, force=False, quiet=False):
    """Run a single function and write results/<suite>/<func>.json."""
    import numpy as np

    sys.path.insert(0, HERE)
    import nm_slcg as slcg
    import suites as suite_lib

    path = os.path.join(RESULTS, suite, func + ".json")
    if os.path.exists(path) and not force:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    module, spec = suite_lib.load(suite, verbose=not quiet)
    bench, LOWER, UPPER, D, max_fes, fstar = suite_lib.settings(module, spec, func)

    # The classical F7 adds uniform noise to every evaluation.  Seeding numpy
    # with 0 is what the published runs did, so F7 is repeatable here.  No
    # other function, and no part of the algorithm, draws a random number.
    if spec["module"] == "classical":
        np.random.seed(0)

    t0 = time.perf_counter()
    best, fes = slcg.run_once(bench, LOWER, UPPER, slcg.geometry(D), max_fes,
                              coefficients=spec["coefficients"])
    seconds = time.perf_counter() - t0

    out = dict(suite=suite, func=func, dim=D, max_fes=max_fes,
               coefficients=spec["coefficients"], fstar=float(fstar),
               best_raw=repr(float(best)),          # exact: repr round-trips
               best=float(best), error=float(best) - float(fstar),
               fes=int(fes), seconds=round(seconds, 2))
    out["verdict"], out["published"] = compare(suite, func, out)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, path)
    return out


def compare(suite, func, out):
    """Compare one result with the published value."""
    if not os.path.exists(REFERENCE):
        return "no-reference", None
    with open(REFERENCE, encoding="utf-8") as fh:
        ref = json.load(fh)["suites"][suite][func]
    if out["best_raw"] == ref["best_raw"]:
        return "==", ref["best_raw"]
    a, b = float(out["best_raw"]), float(ref["best_raw"])
    if a == b or abs(a - b) <= 1e-10 * max(1.0, abs(b)):
        return "~", ref["best_raw"]
    return "DIFFERS", ref["best_raw"]


# ===========================================================================
# Many functions
# ===========================================================================

def jobs_for(args):
    """Expand the command line into a list of (suite, func) pairs."""
    import suites as suite_lib
    if not args:
        wanted = SUITE_ORDER
    else:
        wanted = [args[0]]
        if args[0] not in suite_lib.SPECS:
            raise SystemExit("unknown suite %r; choose from %s"
                             % (args[0], ", ".join(SUITE_ORDER)))
    pairs = []
    for suite in wanted:
        n = suite_lib.SPECS[suite]["funcs"]
        names = ["F%d" % i for i in range(1, n + 1)]
        if len(args) > 1:
            if args[1] not in names:
                raise SystemExit("%s has no function %s" % (suite, args[1]))
            names = [args[1]]
        pairs += [(suite, f) for f in names]
    return pairs


def worker(task):
    """Run one function in a separate process.

    A separate process is used because the CEC modules keep their dimension
    and their cached rotation matrices in module-level globals: running
    cec2022_d10 and cec2022_d20 in one process would mix them up.
    """
    suite, func, force = task
    cmd = [sys.executable, os.path.abspath(__file__), "--one", suite, func]
    if force:
        cmd.append("--force")
    p = subprocess.run(cmd, capture_output=True, text=True)
    return suite, func, p.returncode, (p.stdout + p.stderr).strip()


def main(argv):
    sys.path.insert(0, HERE)
    force = "--force" in argv
    argv = [a for a in argv if a != "--force"]

    workers = 1
    if "--jobs" in argv:
        i = argv.index("--jobs")
        workers = int(argv[i + 1])
        del argv[i:i + 2]

    tasks = [(s, f, force) for s, f in jobs_for(argv)]
    print("NM-SLCG: %d function%s, %d at a time\n"
          % (len(tasks), "" if len(tasks) == 1 else "s", workers))

    t0 = time.time()
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for suite, func, rc, output in pool.map(worker, tasks):
            if rc != 0:
                failures.append("%s %s" % (suite, func))
                print("FAILED  %-12s %-4s\n%s\n" % (suite, func, output), flush=True)
            else:
                print("done    %-12s %s" % (suite, func), flush=True)

    report(tasks, failures, time.time() - t0)


def report(tasks, failures, seconds):
    """Print the summary table and the reproduction verdict."""
    print("\n%-12s %-4s %4s %9s  %-24s %-24s %9s %s"
          % ("suite", "f", "D", "MaxFES", "best value", "error (best - f*)",
             "evals", "vs paper"))
    print("-" * 110)
    counts = {}
    for suite, func, _ in tasks:
        path = os.path.join(RESULTS, suite, func + ".json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        print("%-12s %-4s %4d %9d  %-24.17g %-24.10g %9d %s"
              % (r["suite"], r["func"], r["dim"], r["max_fes"],
                 r["best"], r["error"], r["fes"], r["verdict"]))

    print("-" * 110)
    print("%d function(s) in %.1f min" % (len(tasks), seconds / 60.0))
    exact = counts.get("==", 0)
    close = counts.get("~", 0)
    differ = counts.get("DIFFERS", 0)
    print("reproduction: %d identical to the published value, %d equal to 10 "
          "significant figures, %d different" % (exact, close, differ))
    if failures:
        print("FAILED: %s" % ", ".join(failures))
    if differ or failures:
        print("\nA difference usually means a different numpy/scipy build, not a\n"
              "different algorithm: the polish step calls scipy's Nelder-Mead, "
              "whose\ntie-breaking has changed between releases.  See README.md.")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--one":
        sys.path.insert(0, HERE)
        result = run_one(sys.argv[2], sys.argv[3], force="--force" in sys.argv)
        print(json.dumps(result))
    else:
        main(sys.argv[1:])
