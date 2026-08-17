"""
run_all.py -- experiments, then report, in one command.

    python run_all.py           # full suite (~2 min)
    python run_all.py --quick   # fewer runs, for a smoke test
"""
import sys, time

if __name__ == "__main__":
    t0 = time.time()
    if "--quick" in sys.argv:
        import experiments
        experiments.N_RUNS = 3
        print("[quick] N_RUNS reduced to 3 -- curves will be noisy\n")

    import experiments
    experiments.main()

    print("\n" + "=" * 60 + "\nBuilding PDF report\n" + "=" * 60)
    import make_report
    make_report.build()
    print(f"\nDone in {time.time() - t0:.0f}s. Everything is in results/")
