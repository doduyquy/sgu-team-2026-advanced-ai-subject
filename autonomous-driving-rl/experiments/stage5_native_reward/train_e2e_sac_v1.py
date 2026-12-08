"""Train Stage 5 End-to-End SAC v1: Temporal Delta (818D) + DeepSets NPC Encoder + LayerNorm + 3-Stage Curriculum."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
import random
from time import monotonic

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from cloud.kaggle import runtime
from cloud.kaggle.common import sha
from src.platform.task_context_producer import TaskContextLocalizationError


TIERS = ("Easy", "Medium", "Hard", "Extreme")
BASE_OBS_DIM = 409
TEMPORAL_OBS_DIM = BASE_OBS_DIM * 2  # 818D: [obs_t, clip(obs_t - obs_{t-1}, -10, 10)]

# 3-stage progressive curriculum over normalized training progress [0, 1]
CURRICULUM_STAGES = (
    (0.20, (0.45, 0.40, 0.10, 0.05)),  # Stage 1 (0-20%): master lane-keeping, curves & basic traffic
    (0.55, (0.25, 0.35, 0.25, 0.15)),  # Stage 2 (20-55%): ramp Medium/Hard multi-vehicle intersections
    (1.01, (0.15, 0.25, 0.35, 0.25)),  # Stage 3 (55-100%): heavy Hard/Extreme while retaining Easy/Medium
)


def curriculum_weights(progress: float) -> tuple[float, float, float, float]:
    for threshold, weights in CURRICULUM_STAGES:
        if progress < threshold:
            return weights
    return CURRICULUM_STAGES[-1][1]


def build_temporal_obs(base_obs: np.ndarray, prev_base_obs: np.ndarray | None) -> np.ndarray:
    if prev_base_obs is None:
        delta = np.zeros_like(base_obs, dtype=np.float32)
    else:
        delta = np.clip(base_obs - prev_base_obs, -10.0, 10.0).astype(np.float32)
    return np.concatenate((base_obs.astype(np.float32, copy=False), delta), axis=-1)


class AutonomousDrivingFeaturesExtractor(BaseFeaturesExtractor):
    """Multi-branch LayerNorm + Permutation-Invariant DeepSets NPC extractor for 818D temporal observations."""

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim=features_dim)
        # Branch 1: Core ego + navigation + 240D LiDAR (259D current + 259D delta = 518D)
        self.core_net = nn.Sequential(
            nn.Linear(259 * 2, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        # Branch 2: Permutation-invariant DeepSets over 8 NPCs: (7D current + 7D delta + 1D mask = 15D)
        self.npc_encoder = nn.Sequential(
            nn.Linear(15, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        # Pooled NPC (64 max + 64 mean = 128) + 2 traffic scalars (active_ratio, overflow_ratio) = 130D
        self.traffic_head = nn.Sequential(
            nn.Linear(130, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        # Branch 3: TaskContext waypoints + masks + scalars (84D current + 84D delta = 168D)
        self.task_net = nn.Sequential(
            nn.Linear(84 * 2, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        # Fusion head: 128 + 96 + 64 = 288D -> features_dim (256D)
        self.fusion = nn.Sequential(
            nn.Linear(128 + 96 + 64, features_dim),
            nn.LayerNorm(features_dim),
            nn.SiLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        obs_t = observations[:, :BASE_OBS_DIM]
        obs_d = observations[:, BASE_OBS_DIM:]

        # 1. Core branch
        core_in = torch.cat((obs_t[:, :259], obs_d[:, :259]), dim=-1)
        core_feat = self.core_net(core_in)

        # 2. Permutation-invariant NPC branch (8 actors x 7 features, mask at 315:323, scalars at 323:325)
        actors_t = obs_t[:, 259:315].reshape(-1, 8, 7)
        actors_d = obs_d[:, 259:315].reshape(-1, 8, 7)
        mask = obs_t[:, 315:323].unsqueeze(-1).clamp(0.0, 1.0)  # (B, 8, 1)
        npc_in = torch.cat((actors_t, actors_d, mask), dim=-1)  # (B, 8, 15)
        npc_emb = self.npc_encoder(npc_in)  # (B, 8, 64)

        # Masked mean & masked max pooling over valid vehicles
        mask_sum = mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        npc_mean = (npc_emb * mask).sum(dim=1) / mask_sum  # (B, 64)
        # Replace invalid slots with large negative before max, then zero out if no valid vehicles
        has_any = (mask.sum(dim=1) > 0.5).to(npc_emb.dtype)  # (B, 1)
        masked_for_max = npc_emb.masked_fill(mask < 0.5, -1e4)
        npc_max = masked_for_max.max(dim=1).values * has_any  # (B, 64)

        traffic_scalars = obs_t[:, 323:325]
        traffic_feat = self.traffic_head(torch.cat((npc_max, npc_mean, traffic_scalars), dim=-1))

        # 3. TaskContext branch
        task_in = torch.cat((obs_t[:, 325:409], obs_d[:, 325:409]), dim=-1)
        task_feat = self.task_net(task_in)

        return self.fusion(torch.cat((core_feat, traffic_feat, task_feat), dim=-1))


class E2ECurriculumEnv(runtime.ScheduledEnv):
    """409D -> 818D temporal delta wrapper with 3-stage difficulty curriculum and safe F09 handling."""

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
        weights = curriculum_weights(progress)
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


class E2ESAC(SAC):
    discarded_rows = 0
    optimizer_wall_s = 0.0
    rollout_wall_s = 0.0

    def train(self, gradient_steps, batch_size=64):
        started = monotonic()
        super().train(gradient_steps, batch_size)
        if self.device.type == "cuda":
            runtime.torch.cuda.synchronize(self.device)
        self.optimizer_wall_s += monotonic() - started

    def collect_rollouts(self, *args, **kwargs):
        started = monotonic()
        result = super().collect_rollouts(*args, **kwargs)
        self.rollout_wall_s += monotonic() - started
        return result

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        if any(info.get("localization_discard") for info in infos):
            self.discarded_rows += self.n_envs
            self._last_obs = new_obs
            return
        return super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)


class Progress(BaseCallback):
    def __init__(self, output: Path, milestone: int) -> None:
        super().__init__()
        self.output, self.milestone = output, milestone
        self.started = monotonic()
        self.next_save, self.last_log = milestone, 0
        self.tiers, self.outcomes = Counter(), Counter()
        self.geometries = set()
        self.reset_discards = 0

    def _on_training_start(self):
        self.reset_discards = sum(info["localization_reset_discards"] for info in self.training_env.reset_infos)
        self.log()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            self.tiers[info["tier"]] += 1
            self.geometries.add(info["geometry_sha256"])
            if done:
                self.outcomes[f"{info['tier']}:{info['primary_reason']}"] += 1
        for index, done in enumerate(self.locals["dones"]):
            if done:
                self.reset_discards += self.training_env.reset_infos[index]["localization_reset_discards"]
        if self.num_timesteps - self.last_log >= 2048:
            self.log()
        if self.num_timesteps >= self.next_save:
            self.model.save(self.output / f"step-{self.num_timesteps:07d}.zip")
            self.next_save += self.milestone
        return True

    def log(self):
        elapsed = monotonic() - self.started
        rate = self.num_timesteps / max(elapsed, 1e-6)
        row = {
            "agent": "e2e_sac_v1",
            "environment_decisions": self.num_timesteps,
            "sac_updates": self.model._n_updates,
            "replay_rows": self.model.replay_buffer.size() * self.model.n_envs,
            "discarded_vector_rows": self.model.discarded_rows,
            "skipped_resets": self.reset_discards,
            "elapsed_s": round(elapsed, 2),
            "decisions_per_s": round(rate, 2),
            "simulated_time_factor": round(rate / 10, 2),
            "optimizer_wall_s": round(self.model.optimizer_wall_s, 3),
            "rollout_wall_s": round(self.model.rollout_wall_s, 3),
            "sac_updates_per_s_wall": round(self.model._n_updates / max(elapsed, 1e-6), 2),
            "tier_decisions": dict(self.tiers),
            "distinct_geometry": len(self.geometries),
            "outcomes": dict(self.outcomes),
        }
        with (self.output / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        self.last_log = self.num_timesteps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--capacity", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--milestone", type=int, default=250_000)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    if args.device == "cuda" and not runtime.torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime.torch.set_num_threads(1)
    runtime.torch.set_num_interop_threads(1)

    factories = [partial(E2ECurriculumEnv, w, args.workers, args.seed, args.steps) for w in range(args.workers)]
    env = runtime.DummyVecEnv(factories) if args.workers == 1 else runtime.SubprocVecEnv(factories, start_method="spawn")
    try:
        config = runtime.SOURCE_RECIPE["sac"]
        lr = args.lr if args.lr is not None else config["learning_rate"]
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
            learning_rate=lr,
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
            "lr": lr,
            "observation_dim": TEMPORAL_OBS_DIM,
            "base_obs_dim": BASE_OBS_DIM,
            "architecture": "AutonomousDrivingFeaturesExtractor(Core+DeepSetsNPC+Task+LayerNorm)+SAC(256,256)",
            "curriculum_stages": CURRICULUM_STAGES,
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
