"""Run a short CPU train-to-predict demo on synthetic poses."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from pipeline import run
from predict import predict


def make_pose(action, phase):
    pose = np.zeros((96, 17, 3), dtype=np.float32)
    pose[..., 2] = 1
    pose[:, [5, 6], 1] = -1
    pose[:, [5, 6], 0] = [-.4, .4]
    pose[:, [11, 12], 0] = [-.25, .25]
    wave = np.sin(np.arange(len(pose)) * 2 * np.pi / 24 + phase)
    if action == 'arm_motion':
        pose[:, [9, 10], 1] = -1 + wave[:, None]
    else:
        pose[:, [15, 16], 1] = 1 + wave[:, None]
    return pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    manifest = args.out / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['video_id', 'split', 'raw_label', 'family', 'pose'])
        for split, count in [('train', 8), ('val', 2), ('test', 2)]:
            for action in ('arm_motion', 'leg_motion'):
                for i in range(count):
                    name = f'{split}-{action}-{i}'
                    path = f'{name}.npy'
                    phase = {'train': 0, 'val': .1, 'test': .2}[split] + i * .31
                    np.save(args.out / path, make_pose(action, phase))
                    writer.writerow([name, split, action, action, path])

    checkpoint = args.out / 'checkpoint'
    run(argparse.Namespace(out=checkpoint, seed=41, manifest=manifest, target='direct',
                           model='cycle', epochs=10, device='cpu'))
    raw = np.load(args.out / 'test-arm_motion-0.npy', allow_pickle=False)
    result = predict(raw, checkpoint)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
