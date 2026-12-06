#!/usr/bin/env bash
# User-space training environment for the tested ROCm 7.2.4 WSL stack.
set -euo pipefail

export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
rocm_info=$(/opt/rocm/bin/rocminfo)
if ! grep -q 'gfx1151' <<< "$rocm_info"; then
    printf '%s\n' 'No gfx1151 agent found. Check the Windows driver and the WSL ROCDXG bridge.' >&2
    exit 1
fi

root="${XDG_DATA_HOME:-$HOME/.local/share}"
builder="$root/cw-install-tools"
env_dir="${CW_NEURAL_ENV:-$root/cw-neural-venv}"
amd_wheels='https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4/'
python3 -m venv "$builder"
"$builder/bin/python" -m pip install uv
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$builder/bin/uv" venv --python 3.12 "$env_dir"
fi
"$builder/bin/uv" pip install --python "$env_dir/bin/python" --find-links "$amd_wheels" \
    'torch==2.11.0+rocm7.2.4.lw.git5fbd98f3' 'triton==3.7.0+rocm7.2.4.gitb4e20bbe' \
    'torchaudio==2.11.0+rocm7.2.4.git143129b5' numpy scipy soundfile onnxruntime pytest
"$env_dir/bin/python" - <<'PY'
import torch
import torch.nn.functional as F

assert torch.version.hip is not None and torch.cuda.is_available()
assert 'gfx1151' in torch.cuda.get_device_properties(0).gcnArchName
layer = torch.nn.Linear(32, 10, device='cuda')
x = torch.randn(16, 1, 32, device='cuda')
with torch.autocast('cuda', dtype=torch.bfloat16):
    lp = layer(x).float().log_softmax(-1)
loss = F.ctc_loss(lp, torch.tensor([1, 2, 3], device='cuda'), [16], [3])
loss.backward()
assert bool(layer.weight.grad.isfinite().all())
print(torch.__version__, torch.cuda.get_device_name(), 'BF16 CTC backward OK')
PY
