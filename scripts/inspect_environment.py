"""Record the environment without changing installed packages."""
import json
import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
from importlib import metadata


def collect():
    result = {"recorded_at": datetime.now(timezone.utc).isoformat(),
              "system": platform.platform(), "python": platform.python_version(),
              "python_executable": sys.executable}
    result["packages"] = {}
    for name in ("torch", "pandas", "numpy", "scikit-learn", "scipy", "joblib", "tqdm"):
        try:
            result["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result["packages"][name] = None
    result["project_files_sha256"] = {}
    for name in ("pyproject.toml", "uv.lock", "config/input_split.json", "config/data_exclusions.json"):
        path = Path(name)
        result["project_files_sha256"][name] = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        )
    for name, command in {
        "gpu": ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
        "cuda_compiler": ["nvcc", "--version"],
        "git": ["git", "--version"],
        "upstream_commit": ["git", "-C", "external/Sera-DI", "rev-parse", "HEAD"],
    }.items():
        try:
            p = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=20)
            result[name] = {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as exc:
            result[name] = {"error": str(exc)}
    try:
        import torch
        result["torch_runtime"] = {"cuda_available": torch.cuda.is_available(), "built_with_cuda": torch.version.cuda}
    except Exception as exc:
        result["torch_runtime"] = {"error": str(exc)}
    return result


if __name__ == "__main__":
    path = Path("results/environment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collect(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
