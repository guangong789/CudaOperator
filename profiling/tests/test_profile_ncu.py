import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts import profile_ncu


class ParseRawCsvTest(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).with_name("fixtures") / "core.csv"
        with fixture.open(newline="", encoding="utf-8") as source:
            self.header, self.units, self.record = list(csv.reader(source))
        self.workload = {
            "version": "v0", "mode": "causal", "batch": 1, "heads": 2,
            "seq_len": 67, "head_dim": 64, "warmup": 0, "pid": 1234,
            "grid_size": 2, "block_size": 128, "compute_capability": "8.6",
        }
        self.preset = profile_ncu.local_preset()

    def parse(self, records=None):
        stream = io.StringIO()
        csv.writer(stream).writerows([self.header, self.units, *([self.record] if records is None else records)])
        stream.seek(0)
        return profile_ncu.parse_raw_csv(stream, self.preset, self.workload)

    def replace(self, column, value):
        self.record[self.header.index(column)] = value

    def test_parse_launch_and_convert_units(self):
        launch, metrics = self.parse()
        self.assertEqual(launch["kernel"], profile_ncu.KERNELS["v0"])
        self.assertEqual(launch["process_id"], 1234)
        self.assertEqual(launch["grid"], [2, 1, 1])
        self.assertEqual(launch["block"], [128, 1, 1])
        self.assertEqual(metrics["duration"]["value"], 12500)
        self.assertEqual(metrics["duration"]["unit"], "ns")
        self.assertEqual(metrics["duration"]["raw_value"], "12.5")
        self.assertEqual(metrics["duration"]["raw_unit"], "usecond")
        self.assertEqual(metrics["dynamic_shared_memory"]["value"], 20480)
        self.assertEqual(metrics["waves_per_sm"]["value"], 0.02)
        self.assertEqual(metrics["waves_per_sm"]["unit"], "waves/SM")
        self.assertEqual(metrics["achieved_occupancy"]["value"], 8.34)
        self.assertEqual(metrics["achieved_occupancy"]["unit"], "%")
        self.assertEqual(metrics["sm_throughput"]["value"], 0)
        self.assertEqual(metrics["sm_throughput"]["status"], "ok")

    def test_optional_column_missing(self):
        index = self.header.index(self.preset["metrics"]["dram_throughput"]["name"])
        for row in (self.header, self.units, self.record):
            row.pop(index)
        entry = self.parse()[1]["dram_throughput"]
        self.assertIsNone(entry["value"])
        self.assertEqual(entry["status"], "missing_column")

    def test_required_column_missing(self):
        index = self.header.index("gpu__time_duration.sum")
        for row in (self.header, self.units, self.record):
            row.pop(index)
        with self.assertRaisesRegex(profile_ncu.ProfileError, "Required metric.*missing_column"):
            self.parse()

    def test_optional_na_and_empty(self):
        name = self.preset["metrics"]["achieved_occupancy"]["name"]
        for raw, status in (("N/A", "not_available"), ("", "empty")):
            with self.subTest(raw=raw):
                self.replace(name, raw)
                metric = self.parse()[1]["achieved_occupancy"]
                self.assertIsNone(metric["value"])
                self.assertEqual(metric["raw_value"], raw)
                self.assertEqual(metric["status"], status)

    def test_required_na(self):
        self.replace("gpu__time_duration.sum", "N/A")
        with self.assertRaisesRegex(profile_ncu.ProfileError, "Required metric.*not_available"):
            self.parse()

    def test_rejects_malformed_unit_and_value(self):
        self.replace("launch__registers_per_thread", "7,0")
        with self.assertRaisesRegex(profile_ncu.ProfileError, "Invalid numeric value"):
            self.parse()
        self.replace("launch__registers_per_thread", "70")
        self.units[self.header.index("gpu__time_duration.sum")] = "%"
        with self.assertRaisesRegex(profile_ncu.ProfileError, "Unsupported unit"):
            self.parse()

    def test_empty_and_multiple_launches(self):
        for records in ([], [self.record, self.record]):
            with self.subTest(records=len(records)):
                with self.assertRaisesRegex(profile_ncu.ProfileError, "exactly one launch"):
                    self.parse(records)

    def test_invalid_csv_shape(self):
        with self.assertRaisesRegex(profile_ncu.ProfileError, "does not match its header"):
            self.parse([self.record[:-1]])

    def test_identity_mismatches(self):
        for column, value in (
            ("Kernel Name", "unrelated_kernel"),
            ("Block Size", "(256, 1, 1)"),
            ("Grid Size", "(3, 1, 1)"),
            ("Process ID", "1235"),
            ("CC", "8.9"),
            ("launch__shared_mem_per_block_dynamic", "40960"),
        ):
            with self.subTest(column=column):
                original = self.record[self.header.index(column)]
                self.replace(column, value)
                with self.assertRaises(profile_ncu.ProfileError):
                    self.parse()
                self.replace(column, original)

    def test_requested_mode_must_match_executable(self):
        with self.assertRaisesRegex(profile_ncu.ProfileError, "workload mismatch for mode"):
            profile_ncu.validate_workload(self.workload, {"mode": "non_causal"})

    def test_report_kernel_must_match_workload_version(self):
        self.workload["version"] = "v1"
        with self.assertRaisesRegex(profile_ncu.ProfileError, "Report launch identity disagrees"):
            self.parse()
        self.replace("Kernel Name", profile_ncu.KERNELS["v1"])
        self.assertEqual(self.parse()[0]["kernel"], profile_ncu.KERNELS["v1"])

    def test_v2_uses_grid_product_and_checks_both_axes(self):
        self.workload.update(version="v2", effective_version="v2", grid_size=10)
        self.replace("Kernel Name", profile_ncu.KERNELS["v2"])
        self.replace("Grid Size", "(5, 2, 1)")
        self.replace("launch__grid_size", "10")
        self.assertEqual(self.parse()[0]["grid"], [5, 2, 1])
        self.replace("Grid Size", "(2, 5, 1)")
        with self.assertRaisesRegex(profile_ncu.ProfileError, "Report launch identity disagrees"):
            self.parse()

    def test_v2_fallback_reports_v1_symbol(self):
        self.workload.update(version="v2", effective_version="v1", head_dim=63)
        self.replace("Kernel Name", profile_ncu.KERNELS["v1"])
        self.replace("launch__shared_mem_per_block_dynamic", "20160")
        self.assertEqual(self.parse()[0]["kernel"], profile_ncu.KERNELS["v1"])
        self.workload["effective_version"] = "v2"
        with self.assertRaisesRegex(profile_ncu.ProfileError, "inconsistent effective kernel version"):
            self.parse()

    def test_report_hash_must_match_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            profile_ncu.write_json(manifest, {
                "schema_version": 1,
                "files": {"report": {"sha256": "a" * 64}},
                "workload": self.workload,
            })
            self.assertEqual(profile_ncu.manifest_for_report(manifest, "a" * 64), json.loads(manifest.read_text()))
            with self.assertRaisesRegex(profile_ncu.ProfileError, "SHA-256"):
                profile_ncu.manifest_for_report(manifest, "b" * 64)


if __name__ == "__main__":
    unittest.main()
