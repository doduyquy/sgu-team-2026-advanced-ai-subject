"""
Stage 5 End-to-End SAC v2 + Public-Contract 2D TTC Safety Shield Inference Agent.

Consumes strictly public AgentInputV1 (STATE_DECISION_V1) and emits continuous Box(2) actions.
Combines:
- 818D Temporal Delta observation ([obs_t, clip(obs_t - obs_{t-1}, -10, 10)])
- AutonomousDrivingFeaturesExtractor (Core + Permutation-Invariant DeepSets NPC + TaskContext + LayerNorm)
- Longitudinal 2D TTC Safety Shield + dense-traffic speed cap (9.0 m/s) using strictly public AgentInputV1.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from src.platform import (
    AgentDecision,
    AgentDescriptor,
    AgentInputV1,
    AgentPolicy,
    AgentPublicEpisodeContext,
)
from src.platform.task_context_producer import REFERENCE_TASK_PRODUCER, task_producer_identity
from experiments.stage5_native_reward.train_e2e_sac_v1 import (
    AutonomousDrivingFeaturesExtractor,
    TEMPORAL_OBS_DIM,
    build_temporal_obs,
)
from experiments.stage5_native_reward.evaluate_e2e_ttc_shield import TTCSafetyShield


DEFAULT_SHIELD_CONFIG: Dict[str, Any] = {
    "horizon_s": 2.2,
    "ttc_hard_s": 1.1,
    "ttc_soft_s": 2.0,
    "d_emerg_m": 3.0,
    "time_headway_s": 0.8,
    "dense_speed_cap_mps": 9.0,
    "liveness_creep": False,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Stage5E2ETtcAgent(AgentPolicy):
    """Packaged Platform V1 inference agent for Stage 5 E2E SAC v2 + 2D TTC Safety Shield."""

    agent_id = "stage5_e2e_v2_ttc"
    agent_version = "1.0.0"
    method_family = "HYBRID_RL_SAFETY_SHIELD"

    def __init__(
        self,
        checkpoint_path: Optional[Union[Path, str]] = None,
        expected_sha256: Optional[str] = None,
        shield_config: Optional[Dict[str, Any]] = None,
        *,
        task_context_producer_id: str = REFERENCE_TASK_PRODUCER,
    ) -> None:
        self._task_context_producer_id = task_producer_identity(task_context_producer_id)["id"]
        self._descriptor = AgentDescriptor(
            agent_id=self.agent_id,
            agent_version=self.agent_version,
            input_profile_id="STATE_DECISION_V1",
            action_adapter_id="continuous_box2_v1",
            inference_stochasticity="deterministic",
            stateful_within_episode=True,
            method_family=self.method_family,
        )
        from src.agents.stage5_terminal_preview_v1 import Stage5TerminalPreviewAdapterV1
        from src.training.stage5.observation_encoder import Stage5ObservationEncoder

        self.encoder = Stage5ObservationEncoder(core_only=False)
        self.preview = Stage5TerminalPreviewAdapterV1()
        self._shield_cfg = dict(DEFAULT_SHIELD_CONFIG)
        if shield_config:
            self._shield_cfg.update(shield_config)
        self.shield = TTCSafetyShield(**self._shield_cfg)

        self._model = None
        self._model_path: Optional[Path] = None
        self._model_sha256: Optional[str] = None
        self._prev_base_obs = None

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path, expected_sha256=expected_sha256)

    @property
    def descriptor(self) -> AgentDescriptor:
        return self._descriptor

    @property
    def task_context_producer_id(self) -> str:
        return self._task_context_producer_id

    @property
    def model_sha256(self) -> Optional[str]:
        return self._model_sha256

    def load_checkpoint(
        self,
        path: Union[Path, str],
        expected_sha256: Optional[str] = None,
    ) -> None:
        """Load model.zip (or checkpoint directory containing model.zip + RELEASE.json) with SHA-256 check."""
        from stable_baselines3 import SAC

        _ = AutonomousDrivingFeaturesExtractor
        p = Path(path).resolve()
        if p.is_dir():
            release_file = p / "RELEASE.json"
            if expected_sha256 is None and release_file.exists():
                rel = json.loads(release_file.read_text(encoding="utf-8"))
                expected_sha256 = rel.get("model_sha256")
                if "shield_cfg" in rel:
                    self._shield_cfg.update(rel["shield_cfg"])
                    self.shield = TTCSafetyShield(**self._shield_cfg)
            p = p / "model.zip"
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

        actual_sha = _sha256_file(p)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {p}: expected {expected_sha256}, got {actual_sha}")

        model = SAC.load(str(p), device="cpu")
        if model.observation_space.shape != (TEMPORAL_OBS_DIM,):
            raise ValueError(f"Expected obs dim ({TEMPORAL_OBS_DIM},), got {model.observation_space.shape}")

        self._model = model
        self._model_path = p
        self._model_sha256 = actual_sha

    def reset(self, context: Optional[AgentPublicEpisodeContext] = None) -> None:
        self._prev_base_obs = None
        self.shield.reset()

    def act(
        self,
        state: AgentInputV1,
        *,
        task_context_producer_id: Optional[str] = None,
    ) -> AgentDecision:
        if self._model is None:
            raise RuntimeError("Checkpoint not loaded. Call load_checkpoint() first.")
        from src.training.stage5.pilot_observation_transform import (
            GROUPWISE_PHYSICAL_V1,
            apply_observation_transform,
        )

        raw = self.encoder.encode(state)
        adapted = self.preview.apply(raw)
        base_obs = apply_observation_transform(adapted.observation, GROUPWISE_PHYSICAL_V1["transform_id"])
        obs = build_temporal_obs(base_obs, self._prev_base_obs)
        self._prev_base_obs = base_obs.copy()
        action, _ = self._model.predict(obs, deterministic=True)
        filtered, shield_info = self.shield.filter_action(state, action)
        return AgentDecision(
            filtered,
            {
                "terminal_preview_activated": adapted.activated,
                "model_sha256": self._model_sha256,
                **shield_info,
            },
        )
