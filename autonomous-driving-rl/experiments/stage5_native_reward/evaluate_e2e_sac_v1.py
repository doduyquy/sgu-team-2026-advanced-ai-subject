"""Evaluate Stage 5 End-to-End SAC v1 (818D temporal delta + DeepSets NPC) on the shared Stage 5 evaluator."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
import json
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from cloud.kaggle import final_sac_evaluation as evaluation
from cloud.kaggle.common import sha
# Import extractor & helper so SB3 SAC.load() resolves AutonomousDrivingFeaturesExtractor cleanly.
from experiments.stage5_native_reward.train_e2e_sac_v1 import (
    AutonomousDrivingFeaturesExtractor,
    TEMPORAL_OBS_DIM,
    build_temporal_obs,
)


class E2EPolicy:
    def __init__(self, checkpoint: Path) -> None:
        from stable_baselines3 import SAC
        from src.agents.stage5_terminal_preview_v1 import Stage5TerminalPreviewAdapterV1
        from src.training.stage5.observation_encoder import Stage5ObservationEncoder

        _ = AutonomousDrivingFeaturesExtractor  # ensure symbol is referenced
        self.model = SAC.load(str(checkpoint), device="cpu")
        if self.model.observation_space.shape != (TEMPORAL_OBS_DIM,):
            raise ValueError(f"Checkpoint obs dim mismatch: {self.model.observation_space.shape}")
        self.encoder = Stage5ObservationEncoder(core_only=False)
        self.preview = Stage5TerminalPreviewAdapterV1()
        self._prev_base_obs = None

    def reset(self, _context) -> None:
        self._prev_base_obs = None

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
        return AgentDecision(action.tolist(), {"terminal_preview_activated": adapted.activated})


@lru_cache(maxsize=1)
def policy_for(checkpoint: Path) -> E2EPolicy:
    return E2EPolicy(checkpoint)


def evaluate_case(case, checkpoint: Path, digest: str, traffic: str):
    policy = policy_for(checkpoint)
    with patch.object(evaluation, "agent_for", return_value=policy):
        return evaluation.worker(case, traffic, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "validation"), default="validation")
    parser.add_argument("--traffic", choices=("DEFAULT", "ON", "OFF"), default="ON")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.suite == "smoke":
        from cloud.kaggle.runtime import ScheduledEnv
        env = ScheduledEnv("eval", 0, 0, fixed=("geom_medium_SCTCS_seed11", 33701))
        cases = [env.sampler.get_case_for_geometry_id("geom_medium_SCTCS_seed11", environment_seed=33701)]
        env.close()
    else:
        cases = [case for case, traffic in evaluation.jobs_for("VALIDATION") if traffic == "ON"]

    checkpoint = args.checkpoint.resolve(strict=True)
    digest = sha(checkpoint)
    run = partial(evaluate_case, checkpoint=checkpoint, digest=digest, traffic=args.traffic)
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
        "agent": "e2e_sac_v1",
        "suite": args.suite,
        "traffic": args.traffic,
        "model_sha256": digest,
        **counts,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if counts["technical_failures"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
