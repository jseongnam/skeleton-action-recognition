"""Predict one action from a video or saved COCO-17 keypoint sequence."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pipeline import TCN, pool, prepare_pose, probabilities
from pose import video_poses


def predict(raw_pose, run_dir, device='cpu'):
    with (run_dir / 'report.json').open(encoding='utf-8') as handle:
        report = json.load(handle)

    names = report['classes']
    mode, minimum, rule = report['aggregation']
    tensor, intervals = prepare_pose(raw_pose, report['model'])
    net = TCN(len(names)).to(device)
    weights = torch.load(run_dir / 'weights.pt', map_location=device, weights_only=True)
    net.load_state_dict(weights)

    [(per_cycle, _)] = probabilities(net, [('input', tensor, intervals, 0)], device)
    posterior = pool(per_cycle, intervals, (mode, minimum, rule))
    ranked = np.argsort(-posterior, kind='stable')
    filtered_count = sum(
        (mode == 'all' or kind == mode) and end - start >= minimum
        for kind, start, end in intervals
    )
    return {
        'prediction': names[ranked[0]],
        'probabilities': {names[i]: float(posterior[i]) for i in ranked},
        'frames': len(raw_pose),
        'windows': len(intervals),
        'full_video_fallback': intervals[0][0] == 'fallback',
        'filter_fallback': filtered_count == 0,
        'aggregation': {'mode': mode, 'minimum_frames': minimum, 'rule': rule},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Video or .npy keypoints of shape (T,17,3)')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--pose-weights', default='yolo11n-pose.pt')
    args = parser.parse_args()

    if args.input.suffix.lower() == '.npy':
        raw_pose = np.load(args.input, allow_pickle=False)
    else:
        raw_pose = video_poses(args.input, args.pose_weights)
        if not np.any(raw_pose[..., 2] >= .20):
            parser.error('No confident pose keypoints were detected in the video.')
    result = predict(raw_pose, args.run_dir, args.device)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
