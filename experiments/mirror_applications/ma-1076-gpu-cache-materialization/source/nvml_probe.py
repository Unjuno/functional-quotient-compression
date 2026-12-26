"""Small accelerator inventory. Never reads ratings or runs training."""
import json
import os
from pathlib import Path
import shutil
import subprocess


def probe():
    report = dict(experiment_id="MA-1076", purpose="counter preflight only", model_evaluated=False,
                  nvcc=bool(shutil.which("nvcc")), ncu=bool(shutil.which("ncu")),
                  counter_permission_confirmed=False, optimized_tt_executed=False)
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            n = pynvml.nvmlDeviceGetCount()
            report["devices"] = [str(pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(i)))
                                 for i in range(n)]
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        # NVML device and driver errors are part of this preflight.
        report["error"] = type(exc).__name__
    if report["ncu"]:
        result = subprocess.run(["ncu", "--query-metrics", "--query-metrics-mode", "all"],
                                text=True, capture_output=True, timeout=45)
        report["query_exit"] = result.returncode
        report["advertised"] = {k: k in result.stdout for k in
                                ("dram__bytes_read", "dram__bytes_write", "lts__t_sectors")}
    return report


if __name__ == "__main__":
    out = Path(os.environ.get("OUTPUT_DIR", "."))
    out.mkdir(exist_ok=True, parents=True)
    (out / "metrics.json").write_text(json.dumps(probe(), indent=2, sort_keys=True) + "\n")
