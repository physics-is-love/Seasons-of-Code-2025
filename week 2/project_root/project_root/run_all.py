"""
run_all.py -- simulate, analyse, report, in one command.

    python run_all.py                 # uses config.py
    python run_all.py config_bonus.py # multi-day (bonus) run
"""

import sys

from Simulator import Simulator
from stats import printStats
import make_report

if __name__ == "__main__":
    cfgPath = sys.argv[1] if len(sys.argv) > 1 else None

    print("=" * 66 + "\nSTEP 1/3  simulation\n" + "=" * 66)
    Simulator(cfgPath)

    print("=" * 66 + "\nSTEP 2/3  statistics and plots\n" + "=" * 66)
    printStats.main(cfgPath)

    print("=" * 66 + "\nSTEP 3/3  PDF report\n" + "=" * 66)
    from Simulator import loadConfig
    outDir = getattr(loadConfig(cfgPath), "outputDir", "output")
    make_report.build(outDir)

    print(f"\nDone. Deliverables are in {outDir}/")
