"""Train Stage 5 End-to-End SAC v2: v1 architecture + 1M replay buffer + balanced Stage 3 + cosine LR decay."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
import json
import math
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
from stable_baselines3.common.logger import configure

from cloud.kaggle import runtime
from cloud.kaggle.common import sha
from experiments.stage5_native_reward.train_e2e_sac_v1 import (
    AutonomousDrivingFeaturesExtractor,
    BASE_OBS_DIM,
    E2ESAC,
    Progress,
    TEMPORAL_OBS_DIM,
    TIERS,
    build_temporal_obs,
)
from src.platform.task_context_producer import TaskContextLocalizationError


# Balanced 3-stage curriculum: preserves Easy/Medium competence in Stage 3 while pushing Hard/Extreme
CURRICULUM_STAGES_V2 = (
    (0.20, (0.45, 0.40, 0.10, 0.05)),  # Stage 1 (0-20%): lane-keeping & basic traffic
    (0.55, (0.25, 0.35, 0.25, 0.15)),  # Stage 2 (20-55%): peak 500k distribution (35/96, 5/24 Hard)
    (1.01, (0.25, 0.30, 0.30, 0.15)),  # Stage 3 (55-100%): push Hard to 30% without starving Easy/Medium
)


def curriculum_weights_v2(progress: float) -> tuple[float, float, float, float]:
    for threshold, weights in CURRICULUM_STAGES_V2:
        if progress < threshold:
            return weights
    return CURRICULUM_STAGES_V2[-1][1]


def cosine_lr_schedule(lr_start: float, lr_end: float):
    def schedule(progress_remaining: float) -> float:
        # progress_remaining goes from 1.0 -> 0.0
        elapsed = 1.0 - max(0.0, min(1.0, progress_remaining))
        return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * elapsed))
    return schedule


class E2ECurriculumEnvV2(runtime.ScheduledEnv):
    """409D -> 818D temporal delta wrapper with balanced 3-stage curriculum and safe F09 handling."""

    def __init__(self, worker: int, workers: int, seed: int, total_steps: int) -> None:
        super().__init__("mixed", worker, 0)
        self.workers = workers
        self.run_seed = seed
        self.worker_budget = max(1, total_steps // max(1, workers))
        self.worker_steps = 0
        self.by_tier = defaultdict(list)
        for row in self.rows:
            self.by_tier[row["tier"]].append(row["geometry_id"])
        for tier, geometries in self.by_tier.items():
            random.Random(runtime.seed_for(seed, tier, "e2e-geometry-order")).shuffle(geometries)
        self.tier_cursors = {tier: worker for tier in TIERS}
        self.prev_base_obs: np.ndarray | None = None
        bounds = self.env.observation_space
        low = np.concatenate((bounds.low, np.full_like(bounds.low, -10.0)), axis=-1).astype(np.float32)
        high = np.concatenate((bounds.high, np.full_like(bounds.high, 10.0)), axis=-1).astype(np.float32)
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)

    def reset(self, **kwargs):
        reset_discards = 0
        progress = min(1.0, self.worker_steps / float(self.worker_budget))
        weights = curriculum_weights_v2(progress)
        for _ in range(len(self.rows)):
            ep_idx = self.cursor * self.workers + self.worker
            rng = random.Random(runtime.seed_for(self.run_seed, "e2e-tier", ep_idx))
            tier = rng.choices(TIERS, weights=weights, k=1)[0]
            geometries = self.by_tier[tier]
            g_idx = self.tier_cursors[tier]
            self.tier_cursors[tier] += self.workers
            geometry = geometries[g_idx % len(geometries)]
            self.fixed = geometry, runtime.seed_for(self.run_seed, "environment", ep_idx)
            try:
                base_obs, info = super().reset(**kwargs)
                info["schedule_episode"] = info.pop("episode")
                self.prev_base_obs = base_obs.copy()
                obs = build_temporal_obs(base_obs, None)
                self.last_obs = obs
                self.last_info = {**info, "localization_reset_discards": reset_discards}
                return obs, self.last_info
            except TaskContextLocalizationError:
                self.cursor += 1
                reset_discards += 1
        raise RuntimeError("Could not localize any scheduled training geometry")

    def step(self, action):
        self.worker_steps += 1
        try:
            base_obs, reward, terminated, truncated, info = super().step(action)
        except TaskContextLocalizationError:
            return self.last_obs, 0.0, False, True, {
                **self.last_info,
                "localization_discard": True,
                "primary_reason": "TASK_CONTEXT_LOCALIZATION",
                "clean_success": False,
            }
        obs = build_temporal_obs(base_obs, self.prev_base_obs)
        self.prev_base_obs = base_obs.copy()
        info["schedule_episode"] = info.pop("episode")
        self.last_obs, self.last_info = obs, info
        return obs, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--capacity", type=int, default=1_000_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--milestone", type=int, default=250_000)
    parser.add_argument("--lr-start", type=float, default=1e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    args = parser.parse_args()

    if args.device == "cuda" and not runtime.torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime.torch.set_num_threads(1)
    runtime.torch.set_num_interop_threads(1)

    factories = [partial(E2ECurriculumEnvV2, w, args.workers, args.seed, args.steps) for w in range(args.workers)]
    env = runtime.DummyVecEnv(factories) if args.workers == 1 else runtime.SubprocVecEnv(factories, start_method="spawn")
    try:
        config = runtime.SOURCE_RECIPE["sac"]
        policy_kwargs = {
            "features_extractor_class": AutonomousDrivingFeaturesExtractor,
            "features_extractor_kwargs": {"features_dim": 256},
            "net_arch": {"pi": [256, 256], "qf": [256, 256]},
            "share_features_extractor": False,
        }
        model = E2ESAC(
            "MlpPolicy",
            env,
            device=args.device,
            seed=args.seed,
            buffer_size=args.capacity,
            learning_starts=args.learning_starts,
            train_freq=(4, "step"),
            gradient_steps=2 * args.workers,
            batch_size=config["batch_size"],
            learning_rate=cosine_lr_schedule(args.lr_start, args.lr_end),
            gamma=config["gamma"],
            tau=config["tau"],
            ent_coef=config["ent_coef"],
            target_entropy=config["target_entropy"],
            policy_kwargs=policy_kwargs,
        )
        model.set_logger(configure(str(args.output), ["csv"]))
        if env.observation_space.shape != (TEMPORAL_OBS_DIM,):
            raise ValueError(f"Incorrect observation size: {env.observation_space.shape}")
        identity = {
            **vars(args),
            "output": str(args.output),
            "observation_dim": TEMPORAL_OBS_DIM,
            "base_obs_dim": BASE_OBS_DIM,
            "architecture": "AutonomousDrivingFeaturesExtractor(Core+DeepSetsNPC+Task+LayerNorm)+SAC(256,256)+CosineLR",
            "curriculum_stages": CURRICULUM_STAGES_V2,
            "train_manifest_sha256": sha(runtime.SPLIT_PATH),
            "source_sha256": sha(Path(__file__)),
            "reward": "native_metadrive",
            "warm_start": False,
            "physics_dt_s": 0.02,
            "decision_repeat": 5,
            "nominal_utd": 0.5,
        }
        (args.output / "manifest.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        progress = Progress(args.output, args.milestone)
        model.learn(total_timesteps=args.steps, callback=progress)
        model.save(args.output / "final.zip")
        progress.log()
    finally:
        env.close()


if __name__ == "__main__":
    main()
