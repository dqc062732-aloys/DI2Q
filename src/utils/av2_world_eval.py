"""Local multi-world scoring with independent minimum world ADE."""

import hashlib
import json
from pathlib import Path

import numpy as np

from vendor.av2_mf import metrics
from vendor.av2_mf.submission import ChallengeSubmission


METRIC_PROTOCOL = "independent-world-ade_shared-world-probability"
METRIC_DEFINITION = (
    "Average ADE over actors within each world, then independently minimize over worlds; "
    "minimum mean-FDE world supplies Brier, MR and CR; Brier uses shared world probability. "
    "Displacement/Brier use scene means; MR/CR use global actor counts. "
    "This user-selected local protocol is not claimed to reproduce EvalAI."
)


def verify_official_sources():
    directory = Path(metrics.__file__).parent
    provenance = json.loads((directory / "provenance.json").read_text())
    for name in ("metrics.py", "submission.py", "challenge_1719.json"):
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if digest != provenance["files"][name]["sha256"]:
            raise ValueError(f"Official source checksum mismatch: {name}")
    return provenance


def make_joint_worlds(actors):
    """Rank-match marginal modes and normalize their product over six worlds.

    This is model postprocessing, not an official probability aggregation rule.
    It uses predictions only, never ground truth.
    """
    tracks = {}
    log_probability = np.zeros(6, dtype=np.float64)
    for track in sorted(actors):
        trajectory, probability = actors[track]
        if trajectory.shape != (6, 60, 2) or probability.shape != (6,):
            raise ValueError(f"Invalid marginal prediction shape for {track}")
        if not np.isfinite(trajectory).all() or not np.isfinite(probability).all():
            raise ValueError(f"Non-finite marginal prediction for {track}")
        if (probability < 0).any() or not np.isclose(probability.sum(), 1):
            raise ValueError(f"Invalid marginal probabilities for {track}")
        order = np.argsort(-probability, kind="stable")
        tracks[track] = trajectory[order]
        log_probability += np.log(np.maximum(probability[order], np.finfo(float).tiny))
    if not tracks:
        raise ValueError("Cannot construct a world without actors")
    probability = np.exp(log_probability - log_probability.max())
    probability /= probability.sum()
    return probability, tracks


def score_worlds(predictions, ground_truth):
    if set(predictions) != set(ground_truth):
        raise ValueError("Prediction and GT scenario sets differ")
    sums = dict.fromkeys((
        "avgMinFDE1", "avgMinADE1", "avgMinFDE6", "avgMinADE6",
        "avgBrierMinFDE6", "actorMR6", "actorCR6",
    ), 0.0)
    actor_count = 0
    per_scene = []
    for scenario in sorted(ground_truth):
        probability, tracks = predictions[scenario]
        truth = ground_truth[scenario]
        if set(tracks) != set(truth):
            raise ValueError(f"Actor set differs from GT in {scenario}")
        if probability.shape != (6,) or not np.isclose(probability.sum(), 1):
            raise ValueError(f"Invalid world probabilities in {scenario}")
        order = np.argsort(-probability, kind="stable")
        track_ids = sorted(truth)
        trajectory = np.stack([tracks[track][order] for track in track_ids])
        target = np.stack([truth[track] for track in track_ids])
        probability = probability[order]
        fde = metrics.compute_world_fde(trajectory, target)
        ade = metrics.compute_world_ade(trajectory, target)
        brier = metrics.compute_world_brier_fde(trajectory, target, probability)
        best = int(fde.argmin())
        missed = metrics.compute_world_misses(trajectory, target)[:, best]
        collided = metrics.compute_world_collisions(trajectory)[:, best]
        row = {
            "scenario_id": scenario, "actors": len(track_ids), "best_fde_world": best,
            "avgMinFDE1": float(fde[0]), "avgMinADE1": float(ade[0]),
            "avgMinFDE6": float(fde[best]), "avgMinADE6": float(ade.min()),
            "avgBrierMinFDE6": float(brier[best]),
            "actorMR6": int(missed.sum()), "actorCR6": int(collided.sum()),
        }
        for name in sums:
            sums[name] += row[name]
        actor_count += len(track_ids)
        per_scene.append(row)
    if not per_scene:
        raise ValueError("No scenarios scored")
    result = {
        name: total / (actor_count if name in ("actorMR6", "actorCR6") else len(per_scene))
        for name, total in sums.items()
    }
    return result, per_scene


def write_joint_submission(predictions, path):
    submission = ChallengeSubmission(predictions=predictions)
    submission.to_parquet(path)
    return submission
