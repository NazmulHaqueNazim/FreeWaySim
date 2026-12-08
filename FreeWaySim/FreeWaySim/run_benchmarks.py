"""
Verification benchmarks.  Open in IDLE and press F5.

Runs small test freeways whose correct answers are known from traffic-flow
theory and prints expected versus simulated values.  The same checks are in
the simulator under Analysis > Verification benchmarks.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from freewaysim.benchmarks import THEORY, print_report, run_benchmarks   # noqa: E402

if __name__ == "__main__":
    print("Running verification benchmarks (a few seconds)...\n")
    ok = print_report(run_benchmarks())
    print("\nWhat each benchmark checks:")
    for name, text in THEORY.items():
        print(f"\n{name}\n  {text}")
    print("\nAll benchmarks pass." if ok else "\nSome checks failed - see above.")
