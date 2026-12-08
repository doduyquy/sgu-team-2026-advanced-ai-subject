"""Evaluate Stage 5 E2E SAC v1/v2 with a public-contract 2D TTC Longitudinal Safety Shield."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
import json
import math
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cloud.kaggle import final_sac_evaluation as evaluation
from cloud.kaggle.common import sha
from experiments.stage5_native_reward.train_e2e_sac_v1 import (
    AutonomousDrivingFeaturesExtractor,
    TEMPORAL_OBS_DIM,
    build_temporal_obs,
)


class TTCSafetyShield:
    """Longitudinal safety filter using strictly public AgentInputV1 (traffic_context + ego_motion)."""

    def __init__(
        self,
        horizon_s: float = 2.2,
        ttc_hard_s: float = 1.1,
        ttc_soft_s: float = 2.0,
        d_emerg_m: float = 3.0,
        time_headway_s: float = 0.8,
        dense_speed_cap_mps: float | None = None,
        liveness_creep: bool = False,
    ) -> None:
        self.horizon_s = horizon_s
        self.ttc_hard_s = ttc_hard_s
        self.ttc_soft_s = ttc_soft_s
        self.d_emerg_m = d_emerg_m
        self.time_headway_s = time_headway_s
        self.dense_speed_cap_mps = dense_speed_cap_mps
        self.liveness_creep = liveness_creep
        self.ego_half_len = 2.3
        self.ego_half_wid = 0.95
        self._stopped_steps = 0

    def reset(self) -> None:
        self._stopped_steps = 0

    def _ego_speed_mps(self, state) -> float:
        motion = getattr(state, "ego_motion", None)
        if motion is not None:
            return float(math.hypot(motion.velocity_x_mps, motion.velocity_y_mps))
        # Fallback: core_observation[0..8] contains normalized speed/vel if ego_motion absent
        return 10.0

    def filter_action(self, state, action: np.ndarray) -> tuple[list[float], dict]:
        steer = float(action[0])
        tb = float(action[1])
        v_ego = self._ego_speed_mps(state)
        if v_ego < 1.0:
            self._stopped_steps += 1
        else:
            self._stopped_steps = 0

        tc = state.traffic_context
        actors = tc.actors_array
        mask = tc.validity_mask

        min_ttc = float("inf")
        min_gap_same_lane = float("inf")
        max_closing_same_lane = 0.0

        lat_margin_lane = (0.28 + 0.27 * min(1.0, v_ego / 10.0)) if self.liveness_creep else 0.55
        lat_margin_ttc = (0.25 + 0.25 * min(1.0, v_ego / 10.0)) if self.liveness_creep else 0.50

        steps = int(round(self.horizon_s / 0.1))
        for i in range(len(mask)):
            if not mask[i]:
                continue
            rx, ry, rvx, rvy, rhead, length, width = (float(x) for x in actors[i])
            # Ignore vehicles strictly behind ego that are not overtaking into us from behind
            if rx < -2.0 and rvx <= 0.5:
                continue

            ch = abs(math.cos(rhead))
            sh = abs(math.sin(rhead))
            npc_hx = 0.5 * (length * ch + width * sh)
            npc_hy = 0.5 * (length * sh + width * ch)

            # 1. Same-lane following envelope (ahead of ego)
            if rx > 0.0 and abs(ry) < (self.ego_half_wid + npc_hy + lat_margin_lane):
                gap_x = rx - (self.ego_half_len + npc_hx)
                if gap_x < min_gap_same_lane:
                    min_gap_same_lane = gap_x
                    max_closing_same_lane = max(0.0, -rvx)

            # 2. 2D constant-velocity TTC scan over [0.1s .. horizon_s] (catches crossing traffic at X/T/O)
            # Only check actors currently ahead or entering the forward corridor
            if rx > -1.0:
                thresh_x = self.ego_half_len + npc_hx + 1.1
                thresh_y = self.ego_half_wid + npc_hy + lat_margin_ttc
                for k in range(1, steps + 1):
                    t = 0.1 * k
                    if t >= min_ttc:
                        break
                    px = rx + rvx * t
                    py = ry + rvy * t
                    if abs(px) < thresh_x and abs(py) < thresh_y and px > -1.0:
                        min_ttc = t
                        break

        # Compute longitudinal safe command
        shield_active = False
        safe_tb = tb

        # Same-lane RSS-style braking distance
        safe_gap = self.d_emerg_m + v_ego * self.time_headway_s + (max_closing_same_lane ** 2) / 10.0
        if min_gap_same_lane < self.d_emerg_m:
            safe_tb = min(safe_tb, -1.0)
            shield_active = True
        elif min_gap_same_lane < safe_gap and (max_closing_same_lane > 0.3 or v_ego > 3.0):
            ratio = (safe_gap - min_gap_same_lane) / max(safe_gap - self.d_emerg_m, 1.0)
            brake_cmd = -0.2 - 0.8 * min(1.0, max(0.0, ratio))
            safe_tb = min(safe_tb, brake_cmd)
            shield_active = True

        # 2D TTC crossing/approaching braking
        if min_ttc <= self.ttc_hard_s:
            safe_tb = min(safe_tb, -1.0)
            shield_active = True
        elif min_ttc <= self.ttc_soft_s:
            ratio = (self.ttc_soft_s - min_ttc) / max(self.ttc_soft_s - self.ttc_hard_s, 0.1)
            brake_cmd = -0.15 - 0.85 * min(1.0, max(0.0, ratio))
            safe_tb = min(safe_tb, brake_cmd)
            shield_active = True

        # Optional dense-traffic speed cap (prevents entering 30-70 NPC Extreme junctions at 55+ km/h)
        if self.dense_speed_cap_mps is not None and (tc.active_count >= 5 or tc.overflow_count > 0):
            if v_ego > self.dense_speed_cap_mps + 1.5:
                safe_tb = min(safe_tb, -0.45)
                shield_active = True
            elif v_ego > self.dense_speed_cap_mps:
                safe_tb = min(safe_tb, 0.0)
                shield_active = True

        # Liveness guard: if already nearly stopped and no immediate imminent obstacle, don't hold full brake
        if self.liveness_creep and self._stopped_steps >= 20 and min_gap_same_lane > 1.8 and min_ttc > 0.6:
            # Controlled slow creep into gap to break Extreme junction deadlocks
            if v_ego < 2.5:
                safe_tb = max(safe_tb, min(max(tb, 0.20), 0.30))
                shield_active = False
        elif v_ego < 0.6 and min_gap_same_lane > self.d_emerg_m + 1.0 and min_ttc > self.ttc_hard_s:
            safe_tb = tb
            shield_active = False

        return [steer, float(max(-1.0, min(1.0, safe_tb)))], {
            "shield_active": shield_active,
            "min_ttc": None if not math.isfinite(min_ttc) else round(min_ttc, 2),
        }


class ShieldedE2EPolicy:
    def __init__(self, checkpoint: Path, shield_cfg: dict) -> None:
        from stable_baselines3 import SAC
        from src.agents.stage5_terminal_preview_v1 import Stage5TerminalPreviewAdapterV1
        from src.training.stage5.observation_encoder import Stage5ObservationEncoder

        _ = AutonomousDrivingFeaturesExtractor
        self.model = SAC.load(str(checkpoint), device="cpu")
        if self.model.observation_space.shape != (TEMPORAL_OBS_DIM,):
            raise ValueError(f"Checkpoint obs dim mismatch: {self.model.observation_space.shape}")
        self.encoder = Stage5ObservationEncoder(core_only=False)
        self.preview = Stage5TerminalPreviewAdapterV1()
        self.shield = TTCSafetyShield(**shield_cfg)
        self._prev_base_obs = None

    def reset(self, _context) -> None:
        self._prev_base_obs = None
        self.shield.reset()

    def act(self, state, *, task_context_producer_id):
        from src.platform.agent import AgentDecision
        from src.training.stage5.pilot_observation_transform import (
            GROUPWISE_PHYSICAL_V1,
            apply_observation_transform,
        )

        raw = self.encoder.encode(state)
        adapted = self.preview.apply(raw)
        base_obs = apply_observation_transform(adapted.observation, GROUPWISE_PHYSICAL_V1["transform_id"])
        obs = build_temporal_obs(base_obs, self._prev_base_obs)
        self._prev_base_obs = base_obs.copy()
        action, _ = self.model.predict(obs, deterministic=True)
        filtered, info = self.shield.filter_action(state, action)
        return AgentDecision(filtered, {"terminal_preview_activated": adapted.activated, **info})


@lru_cache(maxsize=1)
def policy_for(checkpoint: Path, shield_json: str) -> ShieldedE2EPolicy:
    return ShieldedE2EPolicy(checkpoint, json.loads(shield_json))


def evaluate_case(case, checkpoint: Path, digest: str, traffic: str, shield_json: str):
    policy = policy_for(checkpoint, shield_json)
    with patch.object(evaluation, "agent_for", return_value=policy):
        return evaluation.worker(case, traffic, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "validation", "test"), default="validation")
    parser.add_argument("--traffic", choices=("DEFAULT", "ON", "OFF"), default="ON")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--horizon-s", type=float, default=2.2)
    parser.add_argument("--ttc-hard-s", type=float, default=1.1)
    parser.add_argument("--ttc-soft-s", type=float, default=2.0)
    parser.add_argument("--d-emerg-m", type=float, default=3.0)
    parser.add_argument("--time-headway-s", type=float, default=0.8)
    parser.add_argument("--dense-speed-cap-mps", type=float, default=None)
    parser.add_argument("--liveness-creep", action="store_true")
    args = parser.parse_args()

    shield_cfg = {
        "horizon_s": args.horizon_s,
        "ttc_hard_s": args.ttc_hard_s,
        "ttc_soft_s": args.ttc_soft_s,
        "d_emerg_m": args.d_emerg_m,
        "time_headway_s": args.time_headway_s,
        "dense_speed_cap_mps": args.dense_speed_cap_mps,
        "liveness_creep": args.liveness_creep,
    }
    shield_json = json.dumps(shield_cfg, sort_keys=True)

    if args.suite == "smoke":
        from cloud.kaggle.runtime import ScheduledEnv
        env = ScheduledEnv("eval", 0, 0, fixed=("geom_medium_SCTCS_seed11", 33701))
        cases = [env.sampler.get_case_for_geometry_id("geom_medium_SCTCS_seed11", environment_seed=33701)]
        env.close()
    elif args.suite == "validation":
        cases = [case for case, traffic in evaluation.jobs_for("VALIDATION") if traffic == "ON"]
    else:
        cases = [case for case, traffic in evaluation.jobs_for("TEST") if traffic == "ON"]

    checkpoint = args.checkpoint.resolve(strict=True)
    digest = sha(checkpoint)
    run = partial(evaluate_case, checkpoint=checkpoint, digest=digest, traffic=args.traffic, shield_json=shield_json)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {"planned": len(cases), "valid": 0, "clean": 0, "technical_failures": 0}
    with (args.output / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=evaluation.initialize) as pool:
            pending = [pool.submit(run, case) for case in cases]
            for future in as_completed(pending):
                result = future.result()
                stream.write(json.dumps(result) + "\n")
                stream.flush()
                if "infrastructure_error" in result:
                    counts["technical_failures"] += 1
                else:
                    counts["valid"] += 1
                    counts["clean"] += bool(result["clean_success"])
    if sha(checkpoint) != digest:
        raise RuntimeError("Checkpoint checksum changed during evaluation")
    report = {
        "canonical_run": False,
        "agent": "e2e_sac_v2_ttc_shield",
        "suite": args.suite,
        "traffic": args.traffic,
        "model_sha256": digest,
        "shield_cfg": shield_cfg,
        **counts,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if counts["technical_failures"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
