"""Explicit host queries, with no PyTorch or CUDA import."""
import subprocess
from datetime import datetime, timezone


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def snapshot():
    fields = ("index,name,driver_version,temperature.gpu,clocks.current.sm,"
              "clocks.current.memory,power.draw,power.limit,memory.used,memory.total,utilization.gpu")
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                gpu=command("nvidia-smi", "--query-gpu=" + fields, "--format=csv"))
