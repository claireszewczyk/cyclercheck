"""Synthetic verification for cyclercheck v0.1 (unittest, no network, no real lab data)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures", "synthetic")
sys.path.insert(0, ROOT)

from cyclercheck.check import check_file  # noqa: E402

REQUIRED_TOP = {"version", "file_sha256", "anomalies", "summary"}
REQUIRED_ANOMALY = {"code", "severity", "message", "cycles", "row_ids", "confidence", "source"}


def fx(name):
    return os.path.join(FIX, name)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cli(*args):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "cyclercheck_cli.py"), *args],
                       capture_output=True, text=True, cwd=ROOT, timeout=300)
    return p


def codes(r):
    return {a["code"] for a in r["anomalies"]}


class SchemaMixin:
    def assert_schema(self, r):
        self.assertTrue(REQUIRED_TOP <= set(r), REQUIRED_TOP - set(r))
        self.assertEqual(r["version"], "0.2")
        self.assertIsInstance(r["anomalies"], list)
        self.assertIsInstance(r["summary"], dict)
        for a in r["anomalies"]:
            self.assertTrue(REQUIRED_ANOMALY <= set(a), REQUIRED_ANOMALY - set(a))
            self.assertIn("rationale", a["confidence"])
            self.assertIn("detector_strength", a["confidence"])
            self.assertNotIn("score", a["confidence"])


class TestClean(unittest.TestCase, SchemaMixin):
    def test_clean_vendor_layouts_have_no_anomalies(self):
        for name in ("clean_arbin.csv", "clean_arbin.tsv", "clean_maccor.txt", "clean_biologic.mpt",
                     "clean_generic_A.csv", "clean_generic_mA.csv"):
            with self.subTest(name=name):
                r = check_file(fx(name))
                self.assert_schema(r)
                self.assertEqual(r["status"], "ok", r["anomalies"])
                self.assertEqual(r["exit_code"], 0)
                self.assertEqual(r["anomalies"], [])
                self.assertEqual(r["file_sha256"], sha(fx(name)))

    def test_amps_and_milliamps_normalize_alike(self):
        out = tempfile.mkdtemp()
        try:
            a = os.path.join(out, "a.csv")
            m = os.path.join(out, "m.csv")
            ra = check_file(fx("clean_generic_A.csv"), clean=a)
            rm = check_file(fx("clean_generic_mA.csv"), clean=m)
            self.assertEqual(ra["exit_code"], 0)
            self.assertEqual(rm["exit_code"], 0)
            da, dm = pd.read_csv(a), pd.read_csv(m)
            self.assertEqual(len(da), len(dm))
            for col in ("time_s", "voltage_V", "current_A", "cycle"):
                pd.testing.assert_series_equal(da[col], dm[col], check_names=False, atol=1e-6, rtol=1e-6)
        finally:
            shutil.rmtree(out)


class TestFaults(unittest.TestCase, SchemaMixin):
    CASES = {
        "fault_reversed_time.csv": "clock_step_backwards",
        "fault_negative_time.csv": "negative_time",
        "fault_skipped_cycle.csv": "missing_cycles",
        "fault_ce_over_100.csv": "coulombic_efficiency_over_100",
        "fault_rest_current_drift.csv": "current_offset_drift",
        "fault_capacity_jump.csv": "capacity_jump",
        "fault_capacity_drop.csv": "capacity_drop",
        "fault_voltage_spike.csv": "voltage_spike",
        "fault_voltage_millivolts.csv": "voltage_out_of_range",
    }

    def test_each_fault_flags_its_code_with_rows(self):
        for name, code in self.CASES.items():
            with self.subTest(name=name):
                before = sha(fx(name))
                r = check_file(fx(name))
                self.assert_schema(r)
                self.assertEqual(r["exit_code"], 1, r)
                self.assertIn(code, codes(r), codes(r))
                hit = [a for a in r["anomalies"] if a["code"] == code][0]
                self.assertGreater(hit["row_count"], 0, hit)
                self.assertEqual(sha(fx(name)), before, "input file was modified")

    def test_faults_point_at_the_planted_cycle(self):
        expect = {
            "fault_reversed_time.csv": ("clock_step_backwards", 10),
            "fault_skipped_cycle.csv": ("missing_cycles", 15),
            "fault_rest_current_drift.csv": ("current_offset_drift", 12),
            "fault_capacity_jump.csv": ("capacity_jump", 18),
            "fault_capacity_drop.csv": ("capacity_drop", 18),
            "fault_voltage_spike.csv": ("voltage_spike", 10),
        }
        for name, (code, cyc) in expect.items():
            with self.subTest(name=name):
                r = check_file(fx(name))
                hit = [a for a in r["anomalies"] if a["code"] == code][0]
                self.assertIn(cyc, hit["cycles"])

    def test_voltage_spike_row_is_the_planted_row(self):
        r = check_file(fx("fault_voltage_spike.csv"))
        hit = [a for a in r["anomalies"] if a["code"] == "voltage_spike"][0]
        self.assertEqual(hit["row_ids"], [5001])


class TestErrors(unittest.TestCase, SchemaMixin):
    def test_missing_columns(self):
        r = check_file(fx("fault_missing_current.csv"))
        self.assert_schema(r)
        self.assertEqual(r["exit_code"], 2)
        self.assertEqual(r["errors"][0]["code"], "missing_columns")
        self.assertIn("current_A", r["errors"][0]["missing"])

    def test_malformed_and_empty(self):
        for name in ("fault_malformed.bin", "fault_malformed.csv", "fault_empty.csv"):
            with self.subTest(name=name):
                r = check_file(fx(name))
                self.assertEqual(r["exit_code"], 2)
                self.assertEqual(r["status"], "error")
                self.assertTrue(r["errors"])

    def test_missing_file(self):
        r = check_file(fx("does_not_exist.csv"))
        self.assertEqual(r["exit_code"], 2)
        self.assertEqual(r["errors"][0]["code"], "file_not_found")


class TestCLI(unittest.TestCase, SchemaMixin):
    def test_json_clean(self):
        p = cli("check", fx("clean_arbin.csv"), "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout)
        self.assert_schema(r)
        self.assertEqual(r["status"], "ok")

    def test_json_flagged(self):
        p = cli("check", fx("fault_reversed_time.csv"), "--json")
        self.assertEqual(p.returncode, 1, p.stderr)
        r = json.loads(p.stdout)
        self.assertIn("clock_step_backwards", codes(r))

    def test_human_summary(self):
        p = cli("check", fx("fault_ce_over_100.csv"))
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("coulombic_efficiency_over_100", p.stdout)
        self.assertIn("status: flagged", p.stdout)
        self.assertFalse(p.stdout.lstrip().startswith("{"))

    def test_error_exit_and_usage(self):
        p = cli("check", fx("fault_missing_current.csv"), "--json")
        self.assertEqual(p.returncode, 2)
        self.assertEqual(json.loads(p.stdout)["errors"][0]["code"], "missing_columns")
        p = cli("check")
        self.assertEqual(p.returncode, 2)

    def test_clean_export_never_overwrites_input(self):
        out = tempfile.mkdtemp()
        try:
            src = os.path.join(out, "in.csv")
            shutil.copy(fx("clean_arbin.csv"), src)
            before = sha(src)
            p = cli("check", src, "--json", "--clean", src)
            self.assertEqual(p.returncode, 2)
            self.assertEqual(sha(src), before)
            dest = os.path.join(out, "clean.csv")
            p = cli("check", src, "--json", "--clean", dest)
            self.assertEqual(p.returncode, 0, p.stdout)
            r = json.loads(p.stdout)
            self.assertTrue(os.path.exists(dest))
            self.assertEqual(r["clean_csv"], os.path.abspath(dest))
            cols = pd.read_csv(dest).columns
            for c in ("row_id", "time_s", "voltage_V", "current_A"):
                self.assertIn(c, cols)
            self.assertEqual(sha(src), before)
        finally:
            shutil.rmtree(out)

    def test_module_entrypoint(self):
        p = subprocess.run([sys.executable, "-m", "cyclercheck", "check", fx("clean_maccor.txt"), "--json"],
                           capture_output=True, text=True, cwd=ROOT, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr)


class TestOfflineAndManifest(unittest.TestCase):
    def test_no_network_calls(self):
        def boom(*a, **k):
            raise AssertionError("network access attempted")
        orig = socket.socket
        socket.socket = boom
        try:
            r = check_file(fx("fault_ce_over_100.csv"))
            self.assertEqual(r["exit_code"], 1)
            self.assertTrue(r["offline"])
            self.assertEqual(r["mapping"]["source"], "rules")
        finally:
            socket.socket = orig

    def test_fixture_manifest_hashes(self):
        with open(os.path.join(FIX, "MANIFEST.sha256.json"), encoding="utf-8") as f:
            man = json.load(f)
        self.assertGreaterEqual(len(man), 15)
        for name, h in man.items():
            self.assertEqual(sha(fx(name)), h, name)


class TestReviewFixes(unittest.TestCase, SchemaMixin):
    def test_clean_export_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "existing.csv")
            with open(dest, "wb") as f:
                f.write(b"keep this content\n")
            p = cli("check", fx("clean_arbin.csv"), "--json", "--clean", dest)
            self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
            r = json.loads(p.stdout)
            self.assertEqual(r["errors"][0]["code"], "clean_export_failed")
            self.assertIsNone(r["clean_csv"])
            with open(dest, "rb") as f:
                self.assertEqual(f.read(), b"keep this content\n")

            broken = os.path.join(tmp, "broken.csv")
            target = os.path.join(tmp, "missing.csv")
            os.symlink(target, broken)
            r = check_file(fx("clean_arbin.csv"), clean=broken)
            self.assertEqual(r["exit_code"], 2)
            self.assertTrue(os.path.islink(broken))
            self.assertFalse(os.path.exists(target))

    def test_empty_clean_path_exits_2(self):
        src = fx("clean_arbin.csv")
        before = sha(src)
        p = cli("check", src, "--clean", "")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("--clean requires a non-empty output path", p.stdout + p.stderr)
        for args in (["--clean", ""], ["--clean="]):
            with self.subTest(args=args):
                p = cli("check", src, "--json", *args)
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                r = json.loads(p.stdout)
                self.assert_schema(r)
                self.assertEqual(r["status"], "error")
                self.assertEqual(r["errors"][0]["code"], "clean_export_failed")
                self.assertIn("--clean requires a non-empty output path", r["errors"][0]["message"])
                self.assertIsNone(r["clean_csv"])
        self.assertEqual(sha(src), before)

    def test_invalid_nominal_capacity(self):
        values = ["0", "-1", "nan", "inf", "-inf", "1e999"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "clean.csv")
            for value in values:
                with self.subTest(value=value):
                    p = cli("check", fx("clean_arbin.csv"), "--json", "--nominal-ah=" + value, "--clean", dest)
                    self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                    r = json.loads(p.stdout)
                    self.assert_schema(r)
                    self.assertEqual(r["errors"][0]["code"], "invalid_nominal_ah")
                    self.assertFalse(os.path.exists(dest))

    def test_valid_nominal_capacity(self):
        r = check_file(fx("clean_arbin.csv"), nominal_ah=3.0)
        self.assert_schema(r)
        self.assertIn(r["exit_code"], (0, 1), r["errors"])

    def test_confidence_contract(self):
        names = list(TestFaults.CASES)
        for name in names:
            with self.subTest(name=name):
                r = check_file(fx(name))
                self.assert_schema(r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
