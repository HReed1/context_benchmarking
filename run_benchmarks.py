#!/usr/bin/env python3
"""
CLI entry point wrapper for the Context Benchmarking Harness.
Enables running the benchmarks from the root directory.
"""
import sys
import os

# Add src/ directory to system path to ensure context_benchmarking package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from context_benchmarking.run_benchmarks import main

if __name__ == "__main__":
    sys.exit(main())
