# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO


class Tracker:
    def __init__(self, model_path):
        self.yolo = YOLO(model_path)

    def track_main_person(self, video_path):
        """
        Runs tracking, selects the main subject (longest track + largest area),
        fills missing frames, and smooths the result.
        """
        # 1. Run YOLO Tracking
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Run inference (stream=True for memory efficiency)
        results = self.yolo.track(
            video_path, conf=0.5, persist=True, verbose=False, stream=True
        )

        # 2. Extract data into a DataFrame
        data = []
        for frame_idx, res in enumerate(tqdm(results, total=total_frames, desc="YoloV8 Tracking")):
            if res.boxes.id is not None:
                ids = res.boxes.id.int().cpu().numpy()
                boxes = res.boxes.xyxy.cpu().numpy()
                for i, box in zip(ids, boxes):
                    # Format: [frame_index, track_id, x1, y1, x2, y2]
                    data.append([frame_idx, i, *box])

        if not data:
            print("No tracks found.")
            return torch.zeros((total_frames, 4))

        df = pd.DataFrame(data, columns=["frame", "id", "x1", "y1", "x2", "y2"])

        # 3. Select the best track (Longest duration -> Largest Area)
        # Calculate area for tie-breaking
        df['area'] = (df['x2'] - df['x1']) * (df['y2'] - df['y1'])
        
        # Sort tracks by Frame Count (desc), then Total Area (desc)
        best_id = df.groupby("id").agg(
            count=("frame", "count"), 
            total_area=("area", "sum")
        ).sort_values(["count", "total_area"], ascending=False).index[0]

        # 4. Filter, Reindex (to fill missing frames with NaN), Interpolate, and Smooth
        track_df = df[df["id"] == best_id].set_index("frame")
        
        # Reindex ensures we have rows 0 to N even if frames are missing
        track_df = track_df[["x1", "y1", "x2", "y2"]].reindex(range(total_frames))
        
        # Linear interpolate missing values, then backfill/ffill edges
        track_df = track_df.interpolate(method="linear").bfill().ffill()
        
        # Smooth with moving average (window=5) (run twice)
        track_df = track_df.rolling(window=5, min_periods=1, center=True).mean()
        track_df = track_df.rolling(window=5, min_periods=1, center=True).mean()

        return torch.tensor(track_df.values, dtype=torch.float32)

    @staticmethod
    def get_cam_int(video_path):
        cap = cv2.VideoCapture(video_path)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        L = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        focal = max(W, H)
        cam_int = np.array([
            [focal, 0, W / 2.],
            [0, focal, H / 2.],
            [0, 0, 1]
        ])
        # Repeat for all frames: (L, 3, 3)
        return np.tile(cam_int[None], (L, 1, 1))