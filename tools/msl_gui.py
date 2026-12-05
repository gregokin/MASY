"""Isolated source launcher for MSL's Phase 1 Case Designer; no installation."""
from pathlib import Path
import sys


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        print("Run with the existing MAPLE interpreter and -I -B.", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from masy.gui.server import main as serve
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
