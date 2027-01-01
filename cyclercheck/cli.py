"""cyclercheck command line.

  cyclercheck check <file> [--json] [--clean <path>] [--nominal-ah <Ah>]
  cyclercheck --version

Exit codes: 0 = checked, no anomalies; 1 = checked, anomalies found; 2 = could not check.
Offline only: no network access is used.
"""
from __future__ import annotations

import argparse
import json
import sys

from .check import VERSION, check_file, format_human


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cyclercheck", description="Offline single-file battery cycler QA.")
    p.add_argument("--version", action="version", version=f"cyclercheck {VERSION}")
    sub = p.add_subparsers(dest="command")
    c = sub.add_parser("check", help="Check one cycler file.")
    c.add_argument("file")
    c.add_argument("--json", action="store_true", help="Print the JSON result instead of a text summary.")
    c.add_argument("--clean", metavar="PATH", help="Also write a normalized CSV to a new file (existing files are never overwritten).")
    c.add_argument("--nominal-ah", type=float, default=None, help="Optional rated capacity in Ah (finite number greater than zero).")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code in (0, None) else 2
    if args.command != "check":
        parser.print_usage(sys.stderr)
        return 2
    r = check_file(args.file, clean=args.clean, nominal_ah=args.nominal_ah)
    if args.json:
        sys.stdout.write(json.dumps(r, indent=2, allow_nan=False, default=str) + "\n")
    else:
        sys.stdout.write(format_human(r) + "\n")
    return int(r["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
