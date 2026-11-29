#!/usr/bin/python3 -I
"""Use the same isolated cargo suite and require the operator-selected API test."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    verify = runpy.run_path(str(Path(__file__).with_name("range_checker.py")))["check"]
    try:
        sys.exit(verify(sys.argv[1:], ("src/lib.rs", "src/merge.rs"), {"operator_selected_api"}))
    except (ValueError, RuntimeError, OSError) as error:
        print(f"checker setup failed: {error}", file=sys.stderr)
        sys.exit(2)
