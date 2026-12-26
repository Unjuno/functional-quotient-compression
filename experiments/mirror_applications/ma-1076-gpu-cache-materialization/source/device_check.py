"""Non-training inspection. Neither software hits nor a CUDA device prove counter access."""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import torch


def inspect():
    has_device = torch.cuda.is_available() and torch.cuda.device_count() > 0
    tools = {key: bool(shutil.which(key)) for key in ["nvidia-smi", "nvcc", "ncu", "nsys"]}
    info = dict(experiment_id="MA-1076", pytorch=str(torch.__version__), cuda_build=torch.version.cuda,
                cuda_available=has_device, cuda_count=torch.cuda.device_count(), commands=tools,
                device=torch.cuda.get_device_name(0) if has_device else None,
                optimized_tt_executed=False, counters_measured=False, training_started=False,
                counter_names_available=False, ready=False)
    if has_device and tools["ncu"]:
        query = subprocess.run(["ncu", "--query-metrics", "--query-metrics-mode", "all"],
                               capture_output=True, timeout=90, text=True)
        info["metric_query_exit"] = query.returncode
        info["counter_names_available"] = query.returncode == 0 and all(
            key in query.stdout for key in ("dram__bytes_read", "dram__bytes_write", "lts__t_sectors"))
    if has_device:
        x = torch.arange(512, device="cuda", dtype=torch.float32)
        assert float((x + 1).sum().cpu()) == 512 * 513 / 2
        torch.cuda.synchronize()
    info["next"] = ("Validate counter permissions and native TT build on this device." if has_device
                    else "Requires an accessible CUDA device and profiling-capable runtime.")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.environ.get("OUTPUT_DIR"))
    args = parser.parse_args()
    result = inspect()
    if args.out:
        destination = Path(args.out)
        destination.mkdir(exist_ok=True, parents=True)
        (destination / "metrics.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))
