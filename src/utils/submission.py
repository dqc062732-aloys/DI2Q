from pathlib import Path

import numpy as np
import torch


def global_predictions(data, trajectory, logits):
    batch, modes, steps, coordinates = trajectory.shape
    theta = data["theta"].double()
    rotation = torch.stack(
        (theta.cos(), theta.sin(), -theta.sin(), theta.cos()), dim=1
    ).reshape(batch, 2, 2)
    origin = data["origin"].double().reshape(batch, 1, 1, 2)
    predictions = torch.matmul(trajectory[..., :2].double(), rotation[:, None]) + origin
    probabilities = torch.softmax(logits.double(), dim=-1)
    return predictions.detach().cpu().numpy(), probabilities.detach().cpu().numpy()


class PredictionWriter:
    def __init__(self, dataset, directory):
        self.dataset = dataset
        self.directory = Path(directory)
        self.predictions = {}

    def format_data(self, data, trajectory, probability, inference=False):
        predictions, probabilities = global_predictions(data, trajectory, probability)
        if inference:
            return predictions, probabilities
        for index, (scenario, track) in enumerate(
            zip(data["scenario_id"], data["track_id"])
        ):
            scenario, track = str(scenario), str(track)
            actors = self.predictions.setdefault(scenario, {})
            if track in actors:
                raise ValueError(f"Duplicate prediction for {scenario}/{track}")
            actors[track] = (predictions[index], probabilities[index])

    def generate_submission_file(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.dataset == "av1":
            import h5py

            arrays = []
            for scenario, actors in self.predictions.items():
                if len(actors) != 1:
                    raise ValueError("AV1 requires one focal actor per sequence")
                trajectory, probability = next(iter(actors.values()))
                if trajectory.shape != (6, 30, 2):
                    raise ValueError(f"Unexpected AV1 shape: {trajectory.shape}")
                coordinates = trajectory.astype(np.float32).reshape(-1, 2)
                identifiers = np.full(
                    (len(coordinates), 1), int(scenario), dtype=np.float64
                )
                scores = np.repeat(probability, 30).reshape(-1, 1)
                arrays.append(
                    np.concatenate((identifiers, coordinates, scores), axis=1)
                )
            path = self.directory / "av1_predictions.h5"
            with h5py.File(path, "w") as file:
                file.create_dataset(
                    "argoverse_forecasting",
                    data=np.concatenate(arrays),
                    compression="gzip",
                    compression_opts=9,
                )
        else:
            from av2.datasets.motion_forecasting.eval.submission import (
                ChallengeSubmission,
            )

            path = self.directory / f"{self.dataset}_predictions.parquet"
            ChallengeSubmission(predictions=self.predictions).to_parquet(path)
        print(path)
        return path


def create_writer(dataset, directory):
    return PredictionWriter(dataset, directory)
