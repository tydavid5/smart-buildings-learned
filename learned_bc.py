"""Learned behavior-cloning policy for Smart Buildings.

Three shared networks (same weights for every zone / AHU), trained by
supervised learning on v2 expert rollouts (see ../train_bc.py and
~/workspace/smart-buildings/learned/):
  zone  (13 -> 2): damper_frac, reheat_frac
  ahu   (16 -> 4): u, pressure, recirc (tanh) + run (sigmoid)
  water (9 -> 1):  water_frac

Inference is pure numpy (no torch at rollout time); weights live in
learned_bc_weights.npz next to this file. Feature computation is shared
with the data collector (learned_features.py), so train and inference see
identical features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from smart_buildings.baselines.learned_features import (
    FeatureContext,
    load_params,
    mlp_forward,
)

_WEIGHTS_PATH = Path(__file__).resolve().parent / "learned_bc_weights.npz"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LearnedBCPolicy:
    def __init__(self, building_meta_data, action_spec):
        self.ctx = FeatureContext(building_meta_data)
        self.params = load_params(_WEIGHTS_PATH)
        print(
            f"Learned BC policy: {self.ctx.n_zones} zones, {self.ctx.n_ahu} AHUs, "
            f"weights from {_WEIGHTS_PATH.name}",
            flush=True,
        )

    @property
    def name(self) -> str:
        return "learned_bc"

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        zone_x, ahu_x, water_x = self.ctx.compute_features(obs)
        zone_raw = mlp_forward(self.params["zone"], zone_x)
        zone_out = _sigmoid(zone_raw)
        ahu_raw = mlp_forward(self.params["ahu"], ahu_x)
        ahu_out = np.empty_like(ahu_raw)
        ahu_out[:, :3] = np.tanh(ahu_raw[:, :3])
        ahu_out[:, 3] = _sigmoid(ahu_raw[:, 3])
        water_frac = float(_sigmoid(mlp_forward(self.params["water"], water_x[None, :]))[0, 0])
        return self.ctx.assemble_action(zone_out, ahu_out, water_frac)
