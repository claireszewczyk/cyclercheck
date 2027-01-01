"""Public/synthetic fixture audit hook (Gemini v0.1 spec).

Checks every file listed in fixtures/synthetic/MANIFEST.sha256.json against its SHA-256,
then runs cyclercheck on each synthetic fixture. fixtures/public/ is reserved for public
NASA / CALCE / Severson / Oxford samples; none are bundled in v0.1, and this hook does not
download anything. Add a MANIFEST.sha256.json there when public samples are approved.

Exit 0 if all hashes match and every fixture returns a JSON result; 1 otherwise.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cyclercheck.check import check_file  # noqa: E402


def audit(folder):
    man_path = os.path.join(folder, "MANIFEST.sha256.json")
    if not os.path.exists(man_path):
        return {"folder": os.path.relpath(folder, ROOT), "status": "no manifest", "files": 0}
    man = json.load(open(man_path))
    bad, results = [], {}
    for name, h in sorted(man.items()):
        p = os.path.join(folder, name)
        ok = os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == h
        if not ok:
            bad.append(name)
            continue
        r = check_file(p)
        results[name] = {"status": r["status"], "exit_code": r["exit_code"],
                         "codes": sorted({a["code"] for a in r["anomalies"]})}
    return {"folder": os.path.relpath(folder, ROOT), "status": "fail" if bad else "ok",
            "files": len(man), "hash_mismatches": bad, "results": results}


def main():
    reports = [audit(os.path.join(ROOT, "fixtures", "synthetic")), audit(os.path.join(ROOT, "fixtures", "public"))]
    print(json.dumps(reports, indent=2))
    return 1 if any(r["status"] == "fail" for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
