"""COCO-17 extraction, normalization and cycle proposals."""
from pathlib import Path
import argparse

import numpy as np
from scipy.signal import find_peaks, savgol_filter


def video_poses(video, weights):
    from ultralytics import YOLO
    model = YOLO(weights)
    frames = []
    for result in model.predict(source=str(video), stream=True, verbose=False):
        pose = np.zeros((17, 3), dtype=np.float32)
        if len(result.boxes) and result.keypoints is not None:
            boxes = result.boxes.xywh.cpu().numpy()
            idx = np.argmax(boxes[:, 2] * boxes[:, 3])
            pose = result.keypoints.data[idx].cpu().numpy()
        frames.append(pose)
    if not frames:
        raise ValueError(f"No decoded frames in {video}")
    return np.stack(frames)


def extract(video, dest, weights):
    poses = video_poses(video, weights)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, poses)


def normalize(raw):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != (17, 3) or len(raw) == 0:
        raise ValueError("Expected raw pose array with shape (T,17,3), T >= 1")
    conf = np.clip(np.nan_to_num(raw[:, :, 2]), 0, 1)
    xy = np.zeros_like(raw[:, :, :2])
    t = np.arange(len(raw))
    for j in range(17):
        valid = (conf[:, j] >= .2) & np.isfinite(raw[:, j, :2]).all(axis=1)
        if valid.any():
            for axis in (0, 1):
                xy[:, j, axis] = np.interp(t, t[valid], raw[valid, j, axis])
    hip = xy[:, [11,12]].mean(axis=1)
    shoulder = xy[:, [5,6]].mean(axis=1)
    scale = np.maximum(np.linalg.norm(xy[:,5]-xy[:,6],axis=1),
                       np.linalg.norm(shoulder-hip,axis=1)).clip(1e-3)
    return np.dstack(((xy-hip[:,None])/scale[:,None,None], conf)).astype(np.float32)


def resample(pose, length):
    flat = pose.reshape(len(pose),51)
    t = np.linspace(0,len(pose)-1,length)
    return np.stack([np.interp(t,np.arange(len(pose)),col) for col in flat.T],axis=1).astype(np.float32)


def proposals(pose):
    cycles = []
    for name,joints in [('arm',slice(5,11)),('leg',slice(11,17)),('combined',slice(5,17))]:
        x = pose[:,joints,:2].reshape(len(pose),-1).astype(float)
        x -= x.mean(axis=0)
        if len(x)<11 or np.linalg.norm(x)<1e-9:
            continue
        x /= np.maximum(x.std(axis=0),1e-8)
        u = np.linalg.svd(x,full_matrices=False)[0][:,0]
        signal = savgol_filter(u,11,2)
        signal -= signal.mean()
        # Direct products over the bounded lag window avoid quadratic correlation.
        lags = np.arange(6,min(180,len(x)-1)+1)
        scores = [np.mean(signal[:-lag]*signal[lag:]) for lag in lags]
        period = lags[np.argmax(scores)]
        options = []
        for sign in (1,-1):
            peaks,props = find_peaks(sign*signal,distance=max(1,int(round(.55*period))),
                                     prominence=.25*signal.std())
            options.append((len(peaks),props['prominences'].mean() if len(peaks) else 0,peaks))
        anchors = max(options,key=lambda item:item[:2])[2]
        for start,end in zip(anchors,anchors[1:]):
            if 4 <= end-start <= 180:
                cycles.append((name,int(start),int(end)))
    return cycles or [('fallback',0,len(pose))]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('video',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--weights',default='yolo11n-pose.pt')
    args=p.parse_args()
    extract(args.video,args.output,args.weights)
