"""Read the mounted NPZ corpus once into memory, then give both arms the same arrays."""
import argparse
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np


def read(path):
    # Large sequential reads avoid many small seeks over the SFTP mount.
    with path.open('rb', buffering=8 << 20) as stream:
        with np.load(io.BytesIO(stream.read())) as z:
            return {k: z[k] for k in ('flat', 'offs')}


def arm_main(arm, gpu, seed, root, corpora):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    from run_cpt import main, t53
    t45 = t53.t45
    original_sampler, original_np = t45.Sampler, t45.np

    class MountedArrays:
        def load(self, p):
            return corpora[Path(p).stem]

        def __getattr__(self, k):
            return getattr(original_np, k)

    def build_sampler(**kw):
        t45.np = MountedArrays()
        try:
            return original_sampler(**kw)
        finally:
            t45.np = original_np

    t45.Sampler = build_sampler
    stock = str(root/'incoming/stock')
    sys.argv = ['run_cpt.py', '--iface', arm, '--seed', str(seed), '--stock', stock]
    main()
    run = json.loads((root/'runs'/f'{arm}_s{seed}'/'result.json').read_text())
    if run['optimizer_updates'] != 5000:
        raise RuntimeError(f'{arm} completed {run["optimizer_updates"]} finite updates')
    for mix in ('1', '0.5'):
        with (root/'logs'/f'eval-{arm}-{seed}-{mix}.log').open('w') as log:
            subprocess.run(
                [sys.executable, '-B', '-u', 'evaluate.py', '--arm', arm,
                 '--seed', str(seed), '--mix', mix, '--stock', stock,
                 '--data-root', '/path/to/time-series/dataset',
                 '--gift-root', str(root/'stream_mount/s12558_gift')],
                stdout=log, stderr=subprocess.STDOUT, check=True,
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--native-gpu', type=int, required=True)
    parser.add_argument('--dual-gpu', type=int, required=True)
    a = parser.parse_args()
    root = Path(__file__).resolve().parent
    mount = Path(os.environ['S45_CACHE'])
    begin = time.monotonic()
    cache = {}
    for subset in sorted(json.loads((mount/'stats.json').read_text())):
        p = mount/f'{subset}.npz'
        cache[subset] = read(p)
        print('READ', subset, p.stat().st_size, round(time.monotonic()-begin), flush=True)
    print('MOUNT_ARRAYS_READY', flush=True)
    go, stop = (root/'logs'/f'{name}-shared-{a.seed}' for name in ('start','stop'))
    while not go.exists():
        if stop.exists():
            sys.exit()
        time.sleep(2)
    children = {}
    for arm, gpu in (('native', a.native_gpu), ('dual', a.dual_gpu)):
        pid = os.fork()
        if pid == 0:
            with (root/'logs'/f'train-{arm}-{a.seed}.log').open('w') as log:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
            arm_main(arm, gpu, a.seed, root, cache)
            sys.exit()
        children[pid] = arm
    del cache
    for pid, arm in children.items():
        _, status = os.waitpid(pid, 0)
        print('PAIRED_ARM_EXIT', arm, os.waitstatus_to_exitcode(status), flush=True)
