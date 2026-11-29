#!/usr/bin/python3 -I
"""Run the independent behavioral suite for both host-selected sample files."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    check = runpy.run_path(str(Path(__file__).with_name("range_checker.py")))["check"]
    try:
        sys.exit(check(sys.argv[1:], ("src/lib.rs", "src/merge.rs")))
    except (ValueError, RuntimeError, OSError) as error:
        print(f"checker setup failed: {error}", file=sys.stderr)
        sys.exit(2)
