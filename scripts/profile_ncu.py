#!/usr/bin/env python3
"""Capture or re-extract a single Flash Attention launch with Nsight Compute."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal, DecimalException
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "out/profiling/flash_attention"
SCHEMA_VERSION = 1
KERNELS = {
    "v0": "_Z18flash_attention_v0ILi16ELi32EEvPKfS1_S1_PfS2_S2_iib",
    "v1": "_Z18flash_attention_v1ILi16ELi32EEvPKfS1_S1_PfS2_S2_iib",
    "v2": "_Z18flash_attention_v2ILi64EEvPKfS1_S1_Pfib",
}
MODES = ("causal", "non_causal")
DIMENSION_OPTIONS = ("batch", "heads", "seq_len", "head_dim")
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")
UNITS = {
    "ns": {"nsecond": 1, "usecond": 1000, "msecond": 1000000, "second": 1000000000},
    "blocks": {"": 1},
    "blocks/SM": {"block": 1},
    "threads": {"": 1},
    "registers/thread": {"register/thread": 1},
    "bytes": {"byte": 1},
    "bytes/block": {"byte/block": 1},
    "bytes/sector": {"byte/sector": 1},
    "conflicts": {"": 1},
    "requests": {"request": 1},
    "sectors": {"sector": 1},
    "wavefronts": {"": 1},
    "waves/SM": {"": 1},
    "warps/active cycle": {"warp": 1, "": 1},
    "warp-cycles/issue cycle": {"inst": 1},
    "threads/instruction": {"": 1},
    "%": {"%": 1},
}


class ProfileError(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ProfileError(f"Expected a JSON object in {path}")
    return data


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def number(text):
    value = text.strip()
    if NUMBER.fullmatch(value) is None:
        raise ProfileError(f"Invalid numeric value {text!r}")
    return Decimal(value.replace(",", ""))


def count(text):
    value = number(text)
    if not 0 <= value <= sys.maxsize or value != value.to_integral_value():
        raise ProfileError(f"Invalid launch count or ID {text!r}")
    return int(value)


def dimensions(text):
    match = re.fullmatch(r"\(\s*([\d,]+),\s*([\d,]+),\s*([\d,]+)\s*\)", text)
    if not match:
        raise ProfileError(f"Invalid launch dimensions {text!r}")
    return [count(value) for value in match.groups()]


def effective_version(version, head_dim):
    return "v1" if version == "v2" and head_dim != 64 else version


def workload_grid(workload):
    heads = workload["batch"] * workload["heads"]
    if effective_version(workload["version"], workload["head_dim"]) == "v2":
        return [(workload["seq_len"] + 15) // 16, heads, 1]
    return [heads, 1, 1]


def validate_workload(workload, requested=None):
    if not isinstance(workload, dict) or workload.get("version") not in KERNELS or workload.get("mode") not in MODES:
        raise ProfileError("Invalid executable workload identity")
    for key in (*DIMENSION_OPTIONS, "grid_size", "block_size", "pid", "warmup"):
        minimum = 0 if key == "warmup" else 1
        if type(workload.get(key)) is not int or workload[key] < minimum:
            raise ProfileError(f"Invalid workload field {key}")
    actual = workload.get("effective_version")
    if (workload["version"] == "v2" or actual is not None) and actual != effective_version(
            workload["version"], workload["head_dim"]):
        raise ProfileError("Executable reported inconsistent effective kernel version")
    if (workload["grid_size"] != math.prod(workload_grid(workload))
            or workload["block_size"] != 128
            or not re.fullmatch(r"\d+\.\d+", workload.get("compute_capability", ""))):
        raise ProfileError("Executable reported inconsistent launch dimensions or compute capability")
    if requested:
        for key, value in requested.items():
            if workload.get(key) != value:
                raise ProfileError(f"Executable workload mismatch for {key}: requested {value!r}, got {workload.get(key)!r}")


def read_metric(metric, fields, units):
    name, unit, required = (metric[key] for key in ("name", "unit", "required"))
    raw = fields.get(name)
    raw_unit = units.get(name)
    entry = {"name": name, "raw_value": raw, "raw_unit": raw_unit, "value": None, "unit": unit}
    if raw is None or raw.strip().upper() in ("", "N/A"):
        reason = "missing_column" if raw is None else ("empty" if not raw.strip() else "not_available")
        if required:
            raise ProfileError(f"Required metric {name}: {reason}")
        return dict(entry, status=reason)

    scale = 1 if raw_unit == metric.get("raw_unit") else UNITS[unit].get(raw_unit)
    if scale is None:
        raise ProfileError(f"Unsupported unit {raw_unit!r} for metric {name} ({unit})")
    value = number(raw) * scale
    if value < 0 or (unit == "ns" and value == 0):
        raise ProfileError(f"Invalid normalized value for metric {name}: {value}")
    if unit in ("blocks", "blocks/SM", "threads", "registers/thread", "bytes", "bytes/block",
                "conflicts", "requests", "sectors", "wavefronts"):
        entry["value"] = count(raw) * scale
    else:
        entry["value"] = float(value)
        if not math.isfinite(entry["value"]):
            raise ProfileError(f"Metric {name} is outside the representable range")
    return dict(entry, status="ok")


def parse_raw_csv(source, preset, workload=None):
    reader = csv.reader(source, strict=True)
    header = next(reader, [])
    units = next(reader, [])
    records = (row for row in reader if row)
    row = next(records, None)
    if not header or len(header) != len(set(header)) or len(units) != len(header):
        raise ProfileError("Expected a unique column header and a matching units row in NCU raw CSV")
    if row is None or next(records, None) is not None:
        raise ProfileError("Expected exactly one launch in NCU raw CSV")
    if len(row) != len(header):
        raise ProfileError("NCU raw CSV launch row does not match its header")

    fields = dict(zip(header, row))
    unit_by_name = dict(zip(header, units))
    launch = {
        "id": count(fields["ID"]),
        "process_id": count(fields["Process ID"]),
        "process_name": fields["Process Name"],
        "kernel": fields["Kernel Name"],
        "context": count(fields["Context"]),
        "stream": count(fields["Stream"]),
        "device": count(fields["Device"]),
        "compute_capability": fields["CC"],
        "grid": dimensions(fields["Grid Size"]),
        "block": dimensions(fields["Block Size"]),
    }
    if launch["kernel"] not in KERNELS.values() or launch["block"] != [128, 1, 1]:
        raise ProfileError("Report kernel or block does not match a supported Flash Attention version")
    if (0 in launch["grid"] or launch["grid"][2] != 1
            or (launch["kernel"] != KERNELS["v2"] and launch["grid"][1] != 1)):
        raise ProfileError("Invalid Flash Attention grid")
    metrics = {key: read_metric(metric, fields, unit_by_name) for key, metric in preset["metrics"].items()}
    if metrics["grid_size"]["value"] != math.prod(launch["grid"]) or metrics["block_size"]["value"] != launch["block"][0]:
        raise ProfileError("Launch size metrics disagree with CSV launch identity")
    if workload is not None:
        validate_workload(workload)
        # All versions store 16 Q rows and 32 rows each of K and V without padding.
        shared_bytes = (16 + 2 * 32) * workload["head_dim"] * 4
        actual = effective_version(workload["version"], workload["head_dim"])
        if (launch["kernel"] != KERNELS[actual]
                or launch["process_id"] != workload["pid"]
                or launch["compute_capability"] != workload["compute_capability"]
                or launch["grid"] != workload_grid(workload)
                or metrics["dynamic_shared_memory"]["value"] != shared_bytes):
            raise ProfileError("Report launch identity disagrees with the confirmed executable workload")
    return launch, metrics


def run_command(command, log, output=None):
    log.write("argv: " + json.dumps(command) + "\n")
    log.flush()
    return subprocess.run(
        command, stdout=output if output is not None else log,
        stderr=log if output is not None else subprocess.STDOUT,
        env={**os.environ, "LC_ALL": "C"},
    )


def probe(command):
    try:
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   env={**os.environ, "LC_ALL": "C"})
    except FileNotFoundError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def ncu_version(ncu, log):
    command = [ncu, "--version"]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "LC_ALL": "C"})
    log.write(f"argv: {json.dumps(command)}\n{completed.stdout}\n")
    match = re.search(r"^Version (.+)$", completed.stdout, re.MULTILINE)
    if completed.returncode or not match:
        raise ProfileError("Unable to determine Nsight Compute CLI version")
    return match.group(1)


def local_preset(name="core"):
    config = read_object(ROOT / "profiling/presets.json")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ProfileError("Unsupported preset schema")
    core = config["core"]
    if name == "core":
        return core
    diagnostic = config[name]
    return {
        **core,
        **diagnostic,
        "sections": core["sections"] + diagnostic["sections"],
        "metrics": {**core["metrics"], **diagnostic["metrics"]},
    }


def manifest_for_report(manifest_path, report_hash):
    manifest = read_object(manifest_path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ProfileError("Unsupported capture manifest schema")
    if manifest["files"]["report"]["sha256"] != report_hash:
        raise ProfileError("Report SHA-256 does not match the capture manifest")
    validate_workload(manifest["workload"])
    return manifest


def extract_report(report, manifest_path, ncu, version, run_dir, log):
    if not report.is_file() or not report.stat().st_size:
        raise ProfileError(f"NCU report is missing or empty: {report}")
    report_hash = sha256(report)
    manifest_hash = sha256(manifest_path) if manifest_path else None
    manifest = manifest_for_report(manifest_path, report_hash) if manifest_path else None
    preset_name = manifest.get("preset_name", "core") if manifest else "core"
    preset = manifest["preset"] if manifest else local_preset()
    workload = manifest["workload"] if manifest else None
    raw_path = run_dir / "raw.csv"
    command = [ncu, "--config-file", "off", "--import", str(report), "--page", "raw", "--csv",
               "--print-units", "base", "--print-kernel-base", "mangled", "--print-metric-instances", "none"]
    with raw_path.open("w", encoding="utf-8") as raw:
        completed = run_command(command, log, output=raw)
    if completed.returncode:
        raise ProfileError(f"NCU report import failed (exit {completed.returncode})")
    with raw_path.open(encoding="utf-8-sig", newline="") as raw:
        launch, metrics = parse_raw_csv(raw, preset, workload)
    if sha256(report) != report_hash:
        raise ProfileError("NCU report changed during extraction")
    if manifest_path and sha256(manifest_path) != manifest_hash:
        raise ProfileError("Capture manifest changed during extraction")
    result = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "status": "manifest_matched" if manifest else "unknown",
            "manifest": str(manifest_path) if manifest else None,
            "manifest_sha256": manifest_hash,
            "workload": workload,
        },
        "files": {"report_sha256": report_hash, "raw_csv_sha256": sha256(raw_path)},
        "launch": launch,
        "metrics": metrics,
        "extractor": {"ncu_version": version, "preset": preset_name, "preset_version": preset["version"], "argv": command},
    }
    write_json(run_dir / "result.json", result)


def capture(args, ncu, version, run_dir, log):
    executable = args.exe.resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ProfileError(f"Build bm_flash_attention first or pass its path via --exe: {executable}")
    executable_hash = sha256(executable)
    commit = probe(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    status = probe(["git", "-C", str(ROOT), "status", "--porcelain=v1"])
    driver = probe(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    driver_versions = set(driver.splitlines()) if driver else set()
    started_at = datetime.now(timezone.utc).isoformat()

    preset = local_preset(args.preset)
    report = run_dir / "capture.ncu-rep"
    target = [str(executable), "--profile", "--version", args.version, "--mode", args.mode,
              "--warmup", str(args.warmup)]
    requested = {"version": args.version, "mode": args.mode, "warmup": args.warmup}
    for key in DIMENSION_OPTIONS:
        if (value := getattr(args, key)) is not None:
            target.extend(["--" + key.replace("_", "-"), str(value)])
            requested[key] = value
    command = [
        ncu, "--config-file", "off", "--check-exit-code", "yes",
        "--kernel-name-base", "mangled", "--kernel-name", KERNELS[effective_version(args.version, args.head_dim or 64)],
        "--launch-skip", str(args.warmup), "--launch-count", "1",
        "--replay-mode", preset["replay_mode"], "--cache-control", preset["cache_control"],
        "--clock-control", preset["clock_control"],
    ]
    for section in preset["sections"]:
        command.extend(["--section", section])
    if preset.get("additional_metrics"):
        command.extend(["--metrics", ",".join(preset["additional_metrics"])])
    command.extend(["--export", str(report), *target])
    completed = run_command(command, log)
    output = Path(log.name).read_text(encoding="utf-8", errors="replace")
    if "ERR_NVGPUCTRPERM" in output:
        raise ProfileError("GPU performance counters denied (ERR_NVGPUCTRPERM)")
    if completed.returncode:
        raise ProfileError(f"NCU or the target program failed (exit {completed.returncode}); see the launch log")
    if not report.is_file() or not report.stat().st_size:
        raise ProfileError("NCU produced no report; check the kernel filter and launch skip in the log")
    config_lines = [line.removeprefix("PROFILE_CONFIG ") for line in output.splitlines()
                    if line.startswith("PROFILE_CONFIG ")]
    if len(config_lines) != 1:
        raise ProfileError("Expected exactly one successful PROFILE_CONFIG from bm_flash_attention")
    workload = json.loads(config_lines[0])
    validate_workload(workload, requested)
    if sha256(executable) != executable_hash:
        raise ProfileError("bm_flash_attention changed during capture")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "operator": "flash_attention",
        "captured_at": started_at,
        "source_checkout": {"commit": commit, "dirty": bool(status) if status is not None else None},
        "driver_version": next(iter(driver_versions)) if len(driver_versions) == 1 else None,
        "workload": workload,
        "preset_name": args.preset,
        "preset": preset,
        "capture": {"ncu_version": version, "argv": command, "launch_skip": args.warmup, "launch_count": 1},
        "files": {
            "executable": {"path": str(executable), "sha256": executable_hash},
            "report": {"path": report.name, "sha256": sha256(report)},
        },
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)
    extract_report(report, manifest_path, ncu, version, run_dir, log)


def integer_argument(value):
    integer = int(value)
    if not 0 <= integer <= 2147483647:
        raise argparse.ArgumentTypeError("expected a non-negative 32-bit integer")
    return integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser("capture", help="profile one Flash Attention launch")
    capture_parser.add_argument("--exe", type=Path, default=ROOT / "build/bm_flash_attention")
    capture_parser.add_argument("--version", choices=KERNELS, default="v0")
    capture_parser.add_argument("--preset", choices=("core", "scheduler", "memory"), default="core")
    capture_parser.add_argument("--mode", choices=MODES, required=True)
    for key in DIMENSION_OPTIONS:
        capture_parser.add_argument("--" + key.replace("_", "-"), type=integer_argument)
    capture_parser.add_argument("--warmup", type=integer_argument, default=0)
    extract_parser = commands.add_parser("extract", help="export metrics from a report without launching a kernel")
    extract_parser.add_argument("report", type=Path)
    extract_parser.add_argument("--manifest", type=Path, help="original manifest (defaults to the report's sibling)")
    for command in (capture_parser, extract_parser):
        command.add_argument("--ncu", default="ncu", help="Nsight Compute executable or path")
    args = parser.parse_args()
    if args.command == "capture" and any(getattr(args, key) == 0 for key in DIMENSION_OPTIONS):
        capture_parser.error("batch, heads, seq-len and head-dim must be positive")

    output_root = OUTPUT_ROOT / (args.version if args.command == "capture" else "offline")
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.command}-{timestamp}-", dir=output_root))
    log_path = run_dir / f"{args.command}.log"
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        try:
            ncu = shutil.which(args.ncu)
            if ncu is None:
                raise ProfileError(f"Nsight Compute CLI not found: {args.ncu}")
            ncu = str(Path(ncu).absolute())
            version = ncu_version(ncu, log)
            if args.command == "capture":
                capture(args, ncu, version, run_dir, log)
            else:
                report = args.report.resolve()
                manifest = args.manifest.resolve() if args.manifest else report.with_name("manifest.json")
                if args.manifest is None and not manifest.exists():
                    manifest = None
                extract_report(report, manifest, ncu, version, run_dir, log)
        except (ProfileError, OSError, ValueError, TypeError, KeyError, csv.Error, DecimalException) as error:
            log.write(f"Error: {error}\n")
            print(f"Error: {error}\nLog: {log_path}", file=sys.stderr)
            return 1
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
