#!/usr/bin/env bash
set -euo pipefail

echo "=== TIME ==="
date -u +"%Y-%m-%dT%H:%M:%SZ"

echo "=== GPU ==="
nvidia-smi || true
nvidia-smi topo -m || true

echo "=== CPU ==="
nproc || true
lscpu | grep -E "Model name|CPU\(s\)|Core\(s\)|Socket|NUMA" || true

echo "=== MEMORY & SHM ==="
free -g || true
df -h /dev/shm /mnt/workspace . || true
echo "ulimit -l: $(ulimit -l)"

echo "=== PYTHON & TORCH & VLLM ==="
python3 - <<'PY'
import sys
print("python:", sys.version.replace("\n", " "))
for mod in ("torch", "vllm", "modelscope"):
    try:
        m = __import__(mod)
        print(f"{mod}:", getattr(m, "__version__", "unknown"))
    except Exception as e:
        print(f"{mod}: NOT_INSTALLED ({e})")
try:
    import torch
    print("cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device_name:", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        print("vram_gb:", round(props.total_memory / (1024**3), 2))
        print("compute_capability:", f"{props.major}.{props.minor}")
except Exception as e:
    print("cuda_check_error:", e)
PY

echo "=== VLLM V1 CPU CHECK ==="
CORES=$(nproc 2>/dev/null || echo 0)
if [ "$CORES" -lt 3 ]; then
  echo "WARNING: CPU cores ($CORES) < 2+1=3; vLLM V1 host overhead may throttle GPU utilization."
else
  echo "OK: CPU cores ($CORES) >= 3."
fi
