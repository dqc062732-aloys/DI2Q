from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
from argoverse.map_representation.map_api import ArgoverseMap

OBJECT_TYPE_MAP = {"AGENT": 0, "AV": 1, "OTHERS": 1}
av1_am = ArgoverseMap()


def _interp_polyline(polyline_xy: np.ndarray, num_points: int = 20) -> np.ndarray:
    if polyline_xy.shape[0] == num_points:
        return polyline_xy.astype(np.float32)
    diffs = np.diff(polyline_xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cumlen[-1])
    if total < 1e-06:
        return np.repeat(polyline_xy[:1], num_points, axis=0).astype(np.float32)
    target = np.linspace(0.0, total, num_points)
    out = np.zeros((num_points, 2), dtype=np.float32)
    j = 0
    for (i, t) in enumerate(target):
        while j < len(cumlen) - 2 and cumlen[j + 1] < t:
            j += 1
        (t0, t1) = (cumlen[j], cumlen[j + 1])
        (p0, p1) = (polyline_xy[j], polyline_xy[j + 1])
        alpha = 0.0 if t1 - t0 < 1e-06 else (t - t0) / (t1 - t0)
        out[i] = (1 - alpha) * p0 + alpha * p1
    return out


class Av1Extractor:
    def __init__(
        self,
        save_path: Path,
        mode: str,
        lane_num_points: int = 20,
        lane_radius: float = 200.0,
    ):
        self.save_path = Path(save_path)
        self.mode = mode
        self.lane_num_points = int(lane_num_points)
        self.lane_radius = float(lane_radius)

    def save(self, raw_path: Path) -> str:
        raw_path = Path(raw_path)
        scenario_id = raw_path.stem
        df = pd.read_csv(raw_path)
        city = str(df["CITY_NAME"].values[0])
        timestamps = list(np.sort(df["TIMESTAMP"].unique()))
        ts_to_idx = {ts: i for (i, ts) in enumerate(timestamps)}
        T = len(timestamps)
        agent_rows = df[df["OBJECT_TYPE"] == "AGENT"]
        if len(agent_rows) == 0:
            raise RuntimeError(f"[{scenario_id}] cannot find OBJECT_TYPE == AGENT")
        agent_id = agent_rows["TRACK_ID"].values[0]
        actor_ids = [agent_id] + [
            tid for tid in df["TRACK_ID"].unique().tolist() if tid != agent_id
        ]
        N = len(actor_ids)
        x = torch.zeros(N, T, 2, dtype=torch.float32)
        x_valid = torch.zeros(N, T, dtype=torch.bool)
        x_attr = torch.zeros(N, 3, dtype=torch.uint8)
        for (tid, actor_df) in df.groupby("TRACK_ID"):
            node_idx = actor_ids.index(tid)
            object_type = str(actor_df["OBJECT_TYPE"].values[0])
            x_attr[node_idx, 0] = OBJECT_TYPE_MAP.get(object_type, 1)
            x_attr[node_idx, 1] = 0
            x_attr[node_idx, 2] = 0
            steps = [ts_to_idx[ts] for ts in actor_df["TIMESTAMP"].values.tolist()]
            pos_xy = np.stack(
                [actor_df["X"].values, actor_df["Y"].values], axis=-1
            ).astype(np.float32)
            x[node_idx, steps] = torch.from_numpy(pos_xy)
            x_valid[node_idx, steps] = True
        (
            lane_positions,
            lane_valid_mask,
            lane_attr,
            is_intersections,
        ) = self.get_lane_features(x_positions=x[0], x_valid=x_valid[0], city=city)
        data: Dict[str, object] = {
            "scenario_id": scenario_id,
            "city": city,
            "actor_ids": actor_ids,
            "x_positions": x,
            "x_valid_mask": x_valid,
            "x_attr": x_attr,
            "lane_positions": lane_positions,
            "lane_valid_mask": lane_valid_mask,
            "lane_attr": lane_attr,
            "is_intersections": is_intersections,
        }
        save_file = self.save_path / f"{scenario_id}.pt"
        torch.save(data, save_file)
        return scenario_id

    def get_lane_features(
        self, x_positions: torch.Tensor, x_valid: torch.Tensor, city: str
    ):
        cand_idx = [0, 9, min(19, x_positions.shape[0] - 1)]
        lane_ids = set()
        for i in cand_idx:
            if i < x_positions.shape[0] and bool(x_valid[i]):
                (px, py) = (float(x_positions[i, 0]), float(x_positions[i, 1]))
                try:
                    lane_ids.update(
                        av1_am.get_lane_ids_in_xy_bbox(px, py, city, self.lane_radius)
                    )
                except Exception:
                    continue
        lanes: List[torch.Tensor] = []
        lane_is_int: List[bool] = []
        for lane_id in lane_ids:
            try:
                centerline = av1_am.get_lane_segment_centerline(lane_id, city)[
                    :, :2
                ].astype(np.float32)
            except Exception:
                continue
            if centerline.shape[0] < 2:
                continue
            centerline = _interp_polyline(centerline, num_points=self.lane_num_points)
            lanes.append(torch.from_numpy(centerline).float())
            is_int = False
            try:
                is_int = bool(av1_am.lane_is_in_intersection(lane_id, city))
            except Exception:
                is_int = False
            lane_is_int.append(is_int)
        if len(lanes) == 0:
            L = self.lane_num_points
            lane_positions = torch.zeros(1, L, 2, dtype=torch.float32)
            lane_valid_mask = torch.zeros(1, L, dtype=torch.bool)
            lane_attr = torch.zeros(1, 3, dtype=torch.float32)
            is_intersections = torch.zeros(1, L, dtype=torch.bool)
            return (lane_positions, lane_valid_mask, lane_attr, is_intersections)
        lane_positions = torch.stack(lanes, dim=0)
        (M, L) = lane_positions.shape[:2]
        lane_valid_mask = torch.ones(M, L, dtype=torch.bool)
        lane_attr = torch.zeros(M, 3, dtype=torch.float32)
        lane_attr[:, 0] = 0.0
        is_intersections = (
            torch.tensor(lane_is_int, dtype=torch.bool).unsqueeze(1).repeat(1, L)
        )
        return (lane_positions, lane_valid_mask, lane_attr, is_intersections)
