"""Headless demo: a short check that the image works (about 15 minutes on an RTX 3090).

Two parts are counted for the RESULT line:
  paper branch (ICRA-26)  Fig. 4 against the paper
  current code            Fig. 5 and Fig. 7 against the authors' rerun of October 2026,
                          and the ordering of the batch sizes in Fig. 4
The end values of Fig. 4 with the current code are printed too, but not counted: they are
known to differ from the paper (see REPLICATION_LOG.md).

GATO_DEMO_GOALS (default 1) and GATO_DEMO_SCENARIOS (default 8) set the sample size.
Solve times are not judged: they need an idle GPU.
"""
import os
import sys

import figures
import pickplace


def main():
    goals = int(os.environ.get("GATO_DEMO_GOALS", "1"))
    scenarios = int(os.environ.get("GATO_DEMO_SCENARIOS", "8"))
    results = {"paper branch, Fig. 4": figures.fig4(goals, code="paper"),
               "current code, Fig. 4 order": figures.fig4(goals, compare_with_paper=False),
               "current code, Fig. 5": figures.fig5()}
    for task in pickplace.PRESETS:
        rows = pickplace.collect("current", task, "10", [1, 8, 32, 128], 1, scenarios)
        rates = pickplace.summarize(f"Fig. 7, current code, task {task}", rows,
                                    ("refresh, all 5 [%]", pickplace.REFRESH[task]))
        results[f"current code, Fig. 7 {task}"] = figures.report(pickplace.check_current(rates, task, rows))
    print()
    for name, ok in results.items():
        print(f"[demo] {'ok    ' if ok else 'NOT OK'}  {name}")
    passed = all(results.values())
    print("[demo] RESULT: " + ("PASS, the build works as expected" if passed else "FAIL, see the checks above"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
