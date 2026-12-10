from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def _rotate(points_xy: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    rot = points_xy.new_zeros(2, 2)
    rot[0, 0] = c
    rot[0, 1] = s
    rot[1, 0] = -s
    rot[1, 1] = c
    return points_xy @ rot.T


class Av1Dataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        split: str,
        num_historical_steps: int = 20,
        sequence_origins: List[int] = [20],
        radius: float = 150.0,
        train_mode: str = "only_focal",
        dt: float = 0.1,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.num_historical_steps = int(num_historical_steps)
        self.sequence_origins = list(sequence_origins)
        self.radius = float(radius)
        self.train_mode = train_mode
        self.dt = float(dt)
        split_dir = self.data_root / split
        self.file_list = sorted([str(p) for p in split_dir.rglob("*.pt")])
        if len(self.file_list) == 0:
            raise FileNotFoundError(f"No .pt files found under {split_dir}")

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, index: int):
        data = torch.load(self.file_list[index])
        scenario_id = os.path.splitext(os.path.basename(self.file_list[index]))[0]
        return self.process(data, scenario_id)

    def process(self, data: Dict, scenario_id: str):
        seq_data = []
        for step in self.sequence_origins:
            seq_data.append(
                self.process_single_agent(
                    data, scenario_id=scenario_id, idx=0, step=int(step)
                )
            )
        return seq_data

    def process_single_agent(
        self, data: Dict, scenario_id: str, idx: int, step: int
    ) -> Dict:
        x = data["x_positions"]
        valid = data["x_valid_mask"]
        attr = data.get("x_attr", torch.zeros(x.size(0), 3, dtype=torch.uint8))
        T = x.size(1)
        num_future_steps = max(0, T - step)
        (st, ed) = (step - self.num_historical_steps, step + num_future_steps)
        st = max(0, st)
        ed = min(T, ed)
        origin = x[idx, step - 1].clone()
        theta = x.new_zeros(())
        if step - 2 >= 0 and bool(valid[idx, step - 1]) and bool(valid[idx, step - 2]):
            d = x[idx, step - 1] - x[idx, step - 2]
            theta = torch.atan2(d[1], d[0])
        dist = torch.norm(x[:, step - 1] - origin, dim=-1)
        ag_mask = (dist < self.radius) & valid[:, step - 1]
        ag_mask[idx] = False
        pos = x[:, st:ed]
        pos = torch.cat([pos[[idx]], pos[ag_mask]], dim=0)
        valid_mask = valid[:, st:ed]
        valid_mask = torch.cat([valid_mask[[idx]], valid_mask[ag_mask]], dim=0)
        attr = torch.cat([attr[[idx]], attr[ag_mask]], dim=0)
        pos = _rotate(pos - origin.view(1, 1, 2), theta)
        l_pos = data.get("lane_positions", torch.zeros(1, 20, 2, dtype=torch.float32))
        l_valid_mask = data.get(
            "lane_valid_mask",
            torch.ones(l_pos.size(0), l_pos.size(1), dtype=torch.bool),
        )
        l_attr = data.get(
            "lane_attr", torch.zeros(l_pos.size(0), 3, dtype=torch.float32)
        )
        l_is_int = data.get(
            "is_intersections",
            torch.zeros(l_pos.size(0), l_pos.size(1), dtype=torch.bool),
        )
        l_ctr_global = l_pos[:, 4:6].mean(dim=1)
        l_keep = (
            torch.norm(l_ctr_global - origin.view(1, 2), dim=-1) < self.radius + 50.0
        )
        if l_keep.any():
            l_pos = l_pos[l_keep]
            l_valid_mask = l_valid_mask[l_keep]
            l_attr = l_attr[l_keep]
            l_is_int = l_is_int[l_keep]
        else:
            l_pos = l_pos[:1]
            l_valid_mask = torch.zeros_like(l_valid_mask[:1])
            l_attr = l_attr[:1] * 0.0
            l_is_int = torch.zeros_like(l_is_int[:1])
        l_pos = _rotate(l_pos - origin.view(1, 1, 2), theta)
        l_ctr = l_pos[:, 4:6].mean(dim=1)
        l_head = torch.atan2(
            l_pos[:, 5, 1] - l_pos[:, 4, 1], l_pos[:, 5, 0] - l_pos[:, 4, 0]
        )
        L = pos.size(1)
        head = pos.new_zeros(pos.size(0), L)
        vel_abs = pos.new_zeros(pos.size(0), L)
        if L >= 2:
            dp = pos[:, 1:] - pos[:, :-1]
            valid_pair = valid_mask[:, 1:] & valid_mask[:, :-1]
            ang = torch.atan2(dp[..., 1], dp[..., 0])
            head[:, 1:] = torch.where(valid_pair, ang, head[:, 1:])
            spd = torch.norm(dp, dim=-1) / self.dt
            vel_abs[:, 1:] = torch.where(valid_pair, spd, vel_abs[:, 1:])
            head[:, 0] = head[:, 1]
            vel_abs[:, 0] = vel_abs[:, 1]
        head_hist = head[:, : self.num_historical_steps]
        vel_hist_abs = vel_abs[:, : self.num_historical_steps]
        valid_hist = valid_mask[:, : self.num_historical_steps]
        pos_hist = pos[:, : self.num_historical_steps]
        pos_ctr = pos_hist[:, self.num_historical_steps - 1].clone()
        tmp_pos = torch.where(
            valid_hist[..., None], pos_hist, torch.zeros_like(pos_hist)
        )
        tmp_vel = torch.where(valid_hist, vel_hist_abs, torch.zeros_like(vel_hist_abs))
        pos_diff = tmp_pos[:, 1:] - tmp_pos[:, :-1]
        diff_mask = valid_hist[:, 1:] & valid_hist[:, :-1]
        x_pos_diff = torch.zeros_like(tmp_pos)
        if self.num_historical_steps >= 2:
            x_pos_diff[:, 1:] = torch.where(
                diff_mask[..., None], pos_diff, torch.zeros_like(pos_diff)
            )
        vel_diff = tmp_vel[:, 1:] - tmp_vel[:, :-1]
        x_vel_diff = torch.zeros_like(tmp_vel)
        if self.num_historical_steps >= 2:
            x_vel_diff[:, 1:] = torch.where(
                diff_mask, vel_diff, torch.zeros_like(vel_diff)
            )
        target = None
        target_diff = None
        target_mask = None
        vel_future_diff = None
        if num_future_steps > 0:
            pos_future = pos[
                :,
                self.num_historical_steps : self.num_historical_steps
                + num_future_steps,
            ]
            valid_future = valid_mask[
                :,
                self.num_historical_steps : self.num_historical_steps
                + num_future_steps,
            ]
            target_mask = valid_future & valid_mask[:, [self.num_historical_steps - 1]]
            target = torch.where(
                target_mask[..., None],
                pos_future - pos_ctr.unsqueeze(1),
                torch.zeros(
                    pos_future.size(0), num_future_steps, 2, device=pos_future.device
                ),
            )
            target_diff = torch.zeros_like(target)
            if num_future_steps >= 1:
                target_diff[:, 0] = target[:, 0]
            if num_future_steps >= 2:
                td = target[:, 1:] - target[:, :-1]
                tmask = target_mask[:, 1:] & target_mask[:, :-1]
                target_diff[:, 1:] = torch.where(
                    tmask[..., None], td, torch.zeros_like(td)
                )
            vel_future_abs = vel_abs[
                :,
                self.num_historical_steps : self.num_historical_steps
                + num_future_steps,
            ]
            vel_future_abs = torch.where(
                valid_future, vel_future_abs, torch.zeros_like(vel_future_abs)
            )
            prev = torch.cat([tmp_vel[:, -1:].clone(), vel_future_abs], dim=1)
            dv = prev[:, 1:] - prev[:, :-1]
            vel_future_diff = torch.where(target_mask, dv, torch.zeros_like(dv))
        out: Dict[str, object] = {
            "target": target,
            "target_diff": target_diff,
            "target_vel_diff": vel_future_diff,
            "target_mask": target_mask,
            "x_positions_diff": x_pos_diff,
            "x_positions": tmp_pos,
            "x_attr": attr,
            "x_centers": pos_ctr,
            "x_angles": head_hist,
            "x_velocity": tmp_vel,
            "x_velocity_diff": x_vel_diff,
            "x_valid_mask": valid_hist,
            "lane_positions": l_pos,
            "lane_centers": l_ctr,
            "lane_angles": l_head,
            "lane_attr": l_attr,
            "lane_valid_mask": l_valid_mask,
            "is_intersections": l_is_int,
            "origin": origin.view(1, 2),
            "theta": theta.view(1),
            "scenario_id": scenario_id,
            "track_id": data.get("actor_ids", ["AGENT"])[idx],
            "timestamp": torch.tensor([step * self.dt], dtype=torch.float32),
        }
        return out


def collate_fn(seq_batch):
    seq_data = []
    for i in range(len(seq_batch[0])):
        batch = [b[i] for b in seq_batch]
        data = {}
        for key in [
            "x_positions_diff",
            "x_attr",
            "x_positions",
            "x_centers",
            "x_angles",
            "x_velocity",
            "x_velocity_diff",
            "lane_positions",
            "lane_centers",
            "lane_angles",
            "lane_attr",
            "is_intersections",
        ]:
            data[key] = pad_sequence([b[key] for b in batch], batch_first=True)
        if batch[0]["target"] is not None:
            data["target"] = pad_sequence(
                [b["target"] for b in batch], batch_first=True
            )
            data["target_diff"] = pad_sequence(
                [b["target_diff"] for b in batch], batch_first=True
            )
            data["target_vel_diff"] = pad_sequence(
                [b["target_vel_diff"] for b in batch], batch_first=True
            )
            data["target_mask"] = pad_sequence(
                [b["target_mask"] for b in batch], batch_first=True, padding_value=False
            )
        for key in ["x_valid_mask", "lane_valid_mask"]:
            data[key] = pad_sequence(
                [b[key] for b in batch], batch_first=True, padding_value=False
            )
        data["x_key_valid_mask"] = data["x_valid_mask"].any(-1)
        data["lane_key_valid_mask"] = data["lane_valid_mask"].any(-1)
        data["scenario_id"] = [b["scenario_id"] for b in batch]
        data["track_id"] = [b["track_id"] for b in batch]
        data["origin"] = torch.cat([b["origin"] for b in batch], dim=0)
        data["theta"] = torch.cat([b["theta"] for b in batch])
        data["timestamp"] = torch.cat([b["timestamp"] for b in batch])
        seq_data.append(data)
    return seq_data
