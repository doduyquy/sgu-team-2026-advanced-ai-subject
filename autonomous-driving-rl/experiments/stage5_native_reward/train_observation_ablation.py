"""Train one arm of the local Stage 5 observation ablation from scratch."""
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
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from cloud.kaggle import runtime
from cloud.kaggle.common import sha
from src.platform.task_context_producer import TaskContextLocalizationError
from src.training.stage5.env_adapter import Stage5TrainingEnv
from src.training.stage5.native_reward_training import NativeMetaDriveRewardTrainingEnv


TIERS = ("Easy", "Hard", "Medium", "Extreme")
DIMENSIONS = {"A": 259, "B": 343, "C": 409}


def observation_for_arm(observation, arm):
    if arm == "B":
        return np.concatenate((observation[..., :259], observation[..., 325:]), axis=-1)
    return observation


class TrainingEnv(runtime.ScheduledEnv):
    def __init__(self, arm, worker, workers, seed):
        super().__init__("mixed", worker, 0)
        self.arm, self.workers, self.run_seed = arm, workers, seed
        self.by_tier = defaultdict(list)
        for row in self.rows:
            self.by_tier[row["tier"]].append(row["geometry_id"])
        for tier, geometries in self.by_tier.items():
            random.Random(runtime.seed_for(seed, tier, "geometry-order")).shuffle(geometries)
        if arm == "A":
            self.env = NativeMetaDriveRewardTrainingEnv(Stage5TrainingEnv(
                sampler=self.sampler, project_root=runtime.ROOT, core_only=True, training_root_seed=seed))
        bounds = self.env.observation_space
        self.observation_space = gym.spaces.Box(observation_for_arm(bounds.low, arm),
                                                observation_for_arm(bounds.high, arm), dtype=np.float32)

    def transform(self, observation):
        if self.arm == "A":
            return observation
        return observation_for_arm(super().transform(observation), self.arm)

    def reset(self, **kwargs):
        reset_discards = 0
        for _ in range(len(self.rows)):
            index = self.cursor * self.workers + self.worker
            tier = TIERS[index % len(TIERS)]
            geometries = self.by_tier[tier]
            geometry = geometries[(index // len(TIERS)) % len(geometries)]
            self.fixed = geometry, runtime.seed_for(self.run_seed, "environment", index)
            try:
                obs, info = super().reset(**kwargs)
                info["schedule_episode"] = info.pop("episode")
                self.last_obs, self.last_info = obs, {**info, "localization_reset_discards": reset_discards}
                return obs, self.last_info
            except TaskContextLocalizationError:
                # ScheduledEnv advances the cursor only after a successful reset.
                self.cursor += 1
                reset_discards += 1
        raise RuntimeError("Could not localize any scheduled training geometry")

    def step(self, action):
        try:
            outcome = super().step(action)
        except TaskContextLocalizationError:
            # Shaped reset signal for SB3 only. No part of this vector step enters replay.
            return self.last_obs, 0., False, True, {**self.last_info, "localization_discard": True,
                "primary_reason": "TASK_CONTEXT_LOCALIZATION", "clean_success": False}
        self.last_obs, _, _, _, self.last_info = outcome
        # SB3 reserves `episode` for the Monitor's statistics dictionary.
        self.last_info["schedule_episode"] = self.last_info.pop("episode")
        return outcome


class AblationSAC(SAC):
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
    def __init__(self, output, arm, milestone):
        super().__init__()
        self.output, self.arm, self.milestone = output, arm, milestone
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
        if self.num_timesteps - self.last_log >= 1024:
            self.log()
        if self.num_timesteps >= self.next_save:
            self.model.save(self.output / f"step-{self.num_timesteps:07d}.zip")
            self.next_save += self.milestone
        return True

    def log(self):
        elapsed = monotonic() - self.started
        rate = self.num_timesteps / max(elapsed, 1e-6)
        row = {"arm": self.arm, "environment_decisions": self.num_timesteps, "sac_updates": self.model._n_updates,
               "replay_rows": self.model.replay_buffer.size() * self.model.n_envs,
               "discarded_vector_rows": self.model.discarded_rows, "skipped_resets": self.reset_discards,
               "elapsed_s": round(elapsed, 2), "decisions_per_s": round(rate, 2), "simulated_time_factor": round(rate / 10, 2),
               "optimizer_wall_s": round(self.model.optimizer_wall_s, 3),
               "rollout_wall_s": round(self.model.rollout_wall_s, 3),
               "sac_updates_per_s_wall": round(self.model._n_updates / max(elapsed, 1e-6), 2),
               "tier_decisions": dict(self.tiers), "distinct_geometry": len(self.geometries), "outcomes": dict(self.outcomes)}
        with (self.output / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        self.last_log = self.num_timesteps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=DIMENSIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=250_000)
    parser.add_argument("--capacity", type=int, default=49_152)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--milestone", type=int, default=25_000)
    args = parser.parse_args()
    if min(args.workers, args.steps, args.capacity, args.milestone) < 1 or not 0 <= args.learning_starts < args.steps:
        parser.error("Expected positive budgets and learning starts below steps")
    if args.device == "cuda" and not runtime.torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime.torch.set_num_threads(1)
    runtime.torch.set_num_interop_threads(1)
    factories = [partial(TrainingEnv, args.arm, worker, args.workers, args.seed) for worker in range(args.workers)]
    env = runtime.DummyVecEnv(factories) if args.workers == 1 else runtime.SubprocVecEnv(factories, start_method="spawn")
    try:
        config = runtime.SOURCE_RECIPE["sac"]
        model = AblationSAC("MlpPolicy", env, device=args.device, seed=args.seed, buffer_size=args.capacity,
            learning_starts=args.learning_starts, train_freq=(4, "step"), gradient_steps=2 * args.workers,
            batch_size=config["batch_size"], learning_rate=config["learning_rate"], gamma=config["gamma"],
            tau=config["tau"], ent_coef=config["ent_coef"], target_entropy=config["target_entropy"],
            policy_kwargs={"net_arch": config["actor_critic_architecture"]})
        model.set_logger(configure(str(args.output), ["csv"]))
        if env.observation_space.shape != (DIMENSIONS[args.arm],):
            raise ValueError(f"Incorrect observation size: {env.observation_space.shape}")
        identity = {**vars(args), "output": str(args.output), "observation_dim": DIMENSIONS[args.arm],
                    "tier_schedule": TIERS, "train_manifest_sha256": sha(runtime.SPLIT_PATH),
                    "source_sha256": sha(Path(__file__)), "reward": "native_metadrive", "warm_start": False,
                    "physics_dt_s": .02, "decision_repeat": 5, "nominal_utd": .5}
        (args.output / "manifest.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        progress = Progress(args.output, args.arm, args.milestone)
        model.learn(total_timesteps=args.steps, callback=progress)
        model.save(args.output / "final.zip")
        progress.log()
    finally:
        env.close()


if __name__ == "__main__":
    main()
