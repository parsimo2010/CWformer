"""CPU-only CI fixture and diagnostic import check."""
import runpy
import subprocess
import sys
from pathlib import Path

import torch

from neural_decoder.conformer import ConformerConfig
from neural_decoder.cwformer import CWFormer, CWFormerConfig


def main():
    for script in sorted(Path("tests/diagnostic").glob("*.py")):
        runpy.run_path(str(script))
    torch.manual_seed(120)
    config = dict(d_model=32, d_ff=64, n_heads=2, n_layers=2, conv_kernel=7, max_cache_len=1475)
    model = CWFormer(CWFormerConfig(conformer=ConformerConfig(**config)))
    # Arm the silence timer once, then keep emitting the same CTC label.
    with torch.no_grad():
        model.ctc_head.bias[2] = 10
    path = Path(sys.argv[1])
    torch.save(dict(model_config=config, model_state_dict=model.state_dict()), path)
    subprocess.run([sys.executable, "tests/test_streaming_equivalence.py", "--checkpoint",
                    str(path), "--device", "cpu", "--min-chars", "6", "--max-chars", "8",
                    "--chunk-ms", "123"], check=True)


if __name__ == "__main__":
    main()
