"""Evaluate a trusted A/B/C snapshot with the shared Stage 5 outcome evaluator."""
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
from experiments.stage5_native_reward.train_observation_ablation import DIMENSIONS, observation_for_arm


class Policy:
    def __init__(self, arm, checkpoint):
        from cloud.kaggle.runtime import load_policy
        from src.agents.stage5_terminal_preview_v1 import Stage5TerminalPreviewAdapterV1
        from src.training.stage5.observation_encoder import Stage5ObservationEncoder

        self.arm = arm
        self.model = load_policy(checkpoint)
        if self.model.observation_space.shape != (DIMENSIONS[arm],):
            raise ValueError(f"Checkpoint dimension is inconsistent with arm {arm}")
        self.encoder = Stage5ObservationEncoder(core_only=arm == "A")
        self.preview = Stage5TerminalPreviewAdapterV1()

    def reset(self, _context):
        pass

    def act(self, state, *, task_context_producer_id):
        from src.platform.agent import AgentDecision
        from src.training.stage5.pilot_observation_transform import (
            GROUPWISE_PHYSICAL_V1, apply_observation_transform,
        )

        observation = self.encoder.encode(state)
        preview_activated = False
        if self.arm != "A":
            adapted = self.preview.apply(observation)
            preview_activated = adapted.activated
            observation = observation_for_arm(
                apply_observation_transform(adapted.observation, GROUPWISE_PHYSICAL_V1["transform_id"]), self.arm
            )
        action, _ = self.model.predict(observation, deterministic=True)
        return AgentDecision(action.tolist(), {"terminal_preview_activated": preview_activated})


@lru_cache(maxsize=1)
def policy_for(arm, checkpoint):
    return Policy(arm, checkpoint)


def evaluate_case(case, arm, checkpoint, digest, traffic):
    from src.launcher import executor
    from src.platform.task_context_producer import LEGACY_TASK_PRODUCER

    original_input = executor.build_launcher_agent_input

    def build_input(env, obs, step, profile, producer):
        if arm == "A":
            return original_input(env, obs, step, "CORE_ONLY_V1", LEGACY_TASK_PRODUCER)
        return original_input(env, obs, step, profile, producer)

    policy = policy_for(arm, checkpoint)
    with patch.object(evaluation, "agent_for", return_value=policy):
        with patch.object(executor, "build_launcher_agent_input", side_effect=build_input):
            return evaluation.worker(case, traffic, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=DIMENSIONS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "validation"), default="smoke")
    parser.add_argument("--traffic", choices=("DEFAULT", "ON", "OFF"), default="DEFAULT")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.suite == "smoke":
        from cloud.kaggle.runtime import ScheduledEnv

        env = ScheduledEnv("eval", 0, 0, fixed=("geom_medium_SCTCS_seed11", 33701))
        cases = [env.sampler.get_case_for_geometry_id("geom_medium_SCTCS_seed11", environment_seed=33701)]
        env.close()
    else:
        cases = [case for case, traffic in evaluation.jobs_for("VALIDATION") if traffic == "ON"]
    checkpoint = args.checkpoint.resolve(strict=True)
    digest = sha(checkpoint)
    run = partial(evaluate_case, arm=args.arm, checkpoint=checkpoint, digest=digest, traffic=args.traffic)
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
    report = {"canonical_run": False, "arm": args.arm, "suite": args.suite, "traffic": args.traffic,
              "model_sha256": digest, **counts}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if counts["technical_failures"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

