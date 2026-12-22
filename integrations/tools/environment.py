"""Explicit host queries, with no PyTorch or CUDA import."""
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def snapshot():
    fields = ("index,name,driver_version,temperature.gpu,clocks.current.sm,"
              "clocks.current.memory,power.draw,power.limit,memory.used,memory.total,utilization.gpu")
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                gpu=command("nvidia-smi", "--query-gpu=" + fields, "--format=csv"))


def source_hashes():
    """Record integration sources with stable, repository-relative keys."""
    base = Path(__file__).resolve().parents[1]
    return {
        f.relative_to(base.parent).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(base.rglob("*")) if f.suffix in {".py", ".cpp", ".h", ".cu", ".sh"} and f.is_file()
    }
