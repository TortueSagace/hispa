#!/usr/bin/env python
"""
ROBOA Benchmark Runner
Usage: python run_benchmark.py [args]
Examples:
  python run_roboa_benchmark.py -s                    # Quick simple bench test
  python run_roboa_benchmark.py -m smol -t A -N 10    # Custom run
  python run_roboa_benchmark.py -lb -lbq              # Quick long bench test
"""

from roboa.cli import main
import warnings; warnings.filterwarnings("ignore")

if __name__ == "__main__":
    main()