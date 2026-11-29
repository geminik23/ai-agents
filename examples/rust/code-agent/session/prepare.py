"""Prepare an independent multi-file project and its trusted checker in a new directory."""
import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPAIR = HERE.parent / "repair-eval"


def prepare(destination):
    toolchain = Path(subprocess.check_output(["rustup", "which", "rustc"], text=True).strip()).parent.parent
    destination.mkdir(mode=0o700, exist_ok=False)
    project = destination / "project"
    shutil.copytree(REPAIR / "fixture", project)
    (project / "src/lib.rs").rename(project / "src/merge.rs")
    shutil.copyfile(HERE / "lib.rs", project / "src/lib.rs")
    (destination / "toolchain").symlink_to(toolchain)
    shutil.copy2(REPAIR / "checker.py", destination / "range_checker.py")
    shutil.copy2(HERE / "checker.py", destination / "checker.py")
    print(project)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination.resolve())
