# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Check every tail length and both sides of representative grid boundaries."""
import subprocess
import tempfile
from pathlib import Path

from gen_hc_cases import write_lamport


def main():
    here = Path(__file__).resolve().parent
    build = here / "../../build"
    kernel = build / "dsv41f_mhc_post_pre_cluster.bin"
    push = here / "../hc_build/k_dsv41_ar_push.bin"
    # Bound fixture storage and GPU allocations per process.
    batches = [range(1, 9), range(9, 18), range(18, 26), range(26, 33),
               (63, 95, 96, 97, 127, 128, 129), (511, 512, 513), (1023, 1024, 1025),
               (2048,), (4095,), (4096,)]
    for sizes in batches:
        with tempfile.TemporaryDirectory() as tmp:
            cases = {}
            for m in sizes:
                case = Path(tmp) / f"cluster-{m}.bin"
                write_lamport(case, m, 51200 + m)
                cases[m] = case
            subprocess.run([here / "test_hc_gpu", kernel, *cases.values(), "--mhc-cluster", "--push", push],
                           check=True)
            for tg, targets in ((1, (1, 7, 16, 17)), (4, (4, 12, 16, 96, 128))):
                selected = [cases[m] for m in targets if m in cases]
                if selected:
                    small = build / f"dsv41f_mhc_post_pre_small_tg{tg}.bin"
                    subprocess.run([here / "test_hc_gpu", small, *selected, "--mhc-cluster",
                                    "--tg", str(tg), "--push", push], check=True)


if __name__ == "__main__":
    main()
