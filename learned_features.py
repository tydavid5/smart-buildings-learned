"""Shared feature builder + numpy MLP inference for the learned Smart Buildings policy.

Design (see LOCAL-WORK-NOTES.md, learned-policy section):
  * Same weights for every zone / every AHU (shared networks), so the policy
    transfers across buildings with different zone/AHU counts. No building id,
    weather label, or hardcoded sizes anywhere.
  * Features are the denormalized quantities the v2 expert's computation uses,
    plus one-step memory proxies that already exist in the observation
    (damper/reheat positions, AHU supply-temp/pressure setpoints), so a
    reactive clone can approximate the expert's small PID integral/derivative
    terms (ki=0.02, integral capped at 10 -> at most +/-0.2 of the output).
  * The expert's deadband error uses the schedule window (comfort in work
    hours, eco otherwise), exactly as v2 does; the zone's own heating/cooling
    setpoint sensors are included as extra features.

Feature layouts (all float32):
  zone (13): [zerr/5, (T-295)/5, (heat_sp-295)/5, (cool_sp-295)/5,
              damper_frac, reheat_frac, airflow_sp/5,
              (ahu_supply_temp-295)/10, ahu_pressure/1000,
              (outside-295)/10, hod_sin, hod_cos, comfort_mode_now]
  ahu (16):  [worst_err/5, mean_err/5, frac_cold, frac_hot, (mean_T-295)/5,
              (supply_temp-295)/10, (supply_temp_sp-295)/10,
              pressure/1000, pressure_sp/1000, recirc_frac,
              cooling_req/n_zones, fan_run, (outside-295)/10,
              hod_sin, hod_cos, comfort_mode_now]
  water (9): [mean_heat_shortfall/4, q25_heat_shortfall/4, max_heat_shortfall/4,
              frac_heating, mean_cool_shortfall/4, (outside-295)/10,
              hod_sin, hod_cos, comfort_mode_now]

Targets (expert v2):
  zone -> [damper_frac, reheat_frac] in [0, 1]
  ahu  -> [u, pressure_norm, recirc_norm, run] with u/pressure/recirc in [-1, 1]
  water -> [water_frac] in [0, 1]
"""

from __future__ import annotations

import re

import numpy as np

ZONE_DIM = 13
AHU_DIM = 16
WATER_DIM = 9


def _num_suffix(name: str) -> int:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else 0


class FeatureContext:
    """Precomputed observation indices and schedule constants for one building."""

    def __init__(self, md):
        self.md = md
        self.field_names = list(md["observation_field_names"])
        self.name_to_idx = {n: i for i, n in enumerate(self.field_names)}
        self.temp_indices = list(md["temp_indices"])
        self.pressure_indices = list(md["pressure_indices"])
        self.water_indices = list(md["water_indices"])
        self.recirc_indices = list(md["recirculation_indices"])
        self.zone_action = md["zone_action_indices"]
        self.n_ahu = len(self.temp_indices)
        self.n_cont = int(md["n_continuous_action"])
        self.n_disc = int(md["n_discrete_action"])
        self.comfort_window = md["comfort_temp_window"]
        self.eco_window = md["eco_temp_window"]
        self.morning_start_hour = md["morning_start_hour"]
        self.evening_start_hour = md["evening_start_hour"]
        obs_norm = md.get("observation_normalization_metadata", {})
        zt = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt.get("sample_mean", 295.0))
        self.zone_temp_std = float(zt.get("sample_std", 5.0))
        dm = obs_norm.get("supply_air_damper_percentage_command", {})
        self.damper_mean = float(dm.get("sample_mean", 0.5))
        self.damper_std = float(dm.get("sample_std", 0.5))
        rh = obs_norm.get("reheat_valve_percentage_command", {})
        self.reheat_mean = float(rh.get("sample_mean", 0.5))
        self.reheat_std = float(rh.get("sample_std", 0.5))

        # Per-AHU zone lists, in the same order v2 uses (AHU ids sorted by
        # numeric suffix; temp/pressure/recirc indices are positional in that
        # same AHU order).
        self.ahu_ids = sorted(md["ahu_zone_assignments"], key=_num_suffix)
        self.ahu_zones = []  # list per AHU of dicts with obs indices + action idx
        for ahu_id in self.ahu_ids:
            zones = []
            for room in md["ahu_zone_assignments"][ahu_id]:
                vav = room.replace("room_", "VAV_")
                temp_f = f"{vav}_zone_air_temperature_sensor"
                if temp_f not in self.name_to_idx:
                    continue
                acts = self.zone_action.get(vav, {})
                zones.append(
                    {
                        "vav": vav,
                        "temp": self.name_to_idx[temp_f],
                        "heat_sp": self.name_to_idx.get(
                            f"{vav}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp": self.name_to_idx.get(
                            f"{vav}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_pos": self.name_to_idx.get(
                            f"{vav}_supply_air_damper_percentage_command"
                        ),
                        "reheat_pos": self.name_to_idx.get(
                            f"{vav}_reheat_valve_percentage_command"
                        ),
                        "airflow_sp": self.name_to_idx.get(
                            f"{vav}_supply_air_flowrate_setpoint"
                        ),
                        "damper_act": acts.get(
                            "supply_air_damper_percentage_command"
                        ),
                        "reheat_act": acts.get("reheat_valve_percentage_command"),
                    }
                )
            self.ahu_zones.append(zones)

        # Flat zone arrays (AHU-major order) for vectorized gathers.
        self.zone_temp_idx = np.array(
            [z["temp"] for zones in self.ahu_zones for z in zones], dtype=int
        )
        self.zone_ahu = np.array(
            [i for i, zones in enumerate(self.ahu_zones) for _ in zones], dtype=int
        )
        self.n_zones = len(self.zone_temp_idx)

        # Per-AHU observation indices (obs prefix is ahs_<ahu_id>_).
        self.ahu_obs = []
        for ahu_id in self.ahu_ids:
            p = f"ahs_{ahu_id}_"
            self.ahu_obs.append(
                {
                    "supply_temp": self.name_to_idx.get(p + "supply_air_temperature_sensor"),
                    "supply_temp_sp": self.name_to_idx.get(
                        p + "supply_air_temperature_setpoint"
                    ),
                    "pressure": self.name_to_idx.get(
                        p + "supply_air_static_pressure_sensor"
                    ),
                    "pressure_sp": self.name_to_idx.get(
                        p + "supply_air_static_pressure_setpoint"
                    ),
                    "recirc": self.name_to_idx.get(p + "recirculation_percentage_command"),
                    "cool_req": self.name_to_idx.get(p + "cooling_request_count"),
                    "fan_run": self.name_to_idx.get(p + "supply_fan_run_command"),
                    "outside": self.name_to_idx.get(p + "outside_air_temperature_sensor"),
                }
            )
        self.hod_sin = self.name_to_idx.get("hod_sin_000")
        self.hod_cos = self.name_to_idx.get("hod_cos_000")
        self.dow_sin = self.name_to_idx.get("dow_sin_000")
        self.dow_cos = self.name_to_idx.get("dow_cos_000")
        self.comfort_now = self.name_to_idx.get("comfort_mode_now")
        self.comfort_soon = self.name_to_idx.get("comfort_mode_soon")

    # helpers
    def _hour_day(self, obs):
        def cyc(s, c, period):
            if s is None or c is None:
                return 0
            angle = np.arctan2(obs[s], obs[c])
            if angle < 0:
                angle += 2 * np.pi
            return int(np.floor(period * angle / (2 * np.pi)))

        hour = cyc(self.hod_sin, self.hod_cos, 24)
        day = cyc(self.dow_sin, self.dow_cos, 7)
        return hour, day

    @staticmethod
    def _deadband_error(temp, low, high):
        """Signed deadband error, v2 convention: >0 too cold, <0 too hot."""
        return np.where(
            temp < low, low - temp, np.where(temp > high, high - temp, 0.0)
        )

    def _opt(self, obs, idx, default=0.0):
        return float(obs[idx]) if idx is not None else default

    # main entry
    def compute_features(self, obs):
        """Return (zone_X (Z,13), ahu_X (A,16), water_X (9,)) float32 arrays."""
        hour, day = self._hour_day(obs)
        is_work = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        low, high = self.comfort_window if is_work else self.eco_window
        hod_sin = float(obs[self.hod_sin]) if self.hod_sin is not None else 0.0
        hod_cos = float(obs[self.hod_cos]) if self.hod_cos is not None else 0.0
        comfort_now = float(obs[self.comfort_now]) if self.comfort_now is not None else 0.0

        temps = obs[self.zone_temp_idx] * self.zone_temp_std + self.zone_temp_mean
        zerr = self._deadband_error(temps, low, high)

        # Outside air: mean across AHUs that report it.
        outs = [
            float(obs[a["outside"]])
            for a in self.ahu_obs
            if a["outside"] is not None
        ]
        outside = float(np.mean(outs)) if outs else 295.0

        zone_x = np.zeros((self.n_zones, ZONE_DIM), dtype=np.float32)
        zone_x[:, 0] = zerr / 5.0
        zone_x[:, 1] = (temps - 295.0) / 5.0
        # Per-zone setpoints / positions / AHU state, gathered per zone.
        flat_zones = [z for zones in self.ahu_zones for z in zones]
        for j, z in enumerate(flat_zones):
            a = self.ahu_obs[self.zone_ahu[j]]
            zone_x[j, 2] = (self._opt(obs, z["heat_sp"], low) - 295.0) / 5.0
            zone_x[j, 3] = (self._opt(obs, z["cool_sp"], high) - 295.0) / 5.0
            zone_x[j, 4] = (
                self._opt(obs, z["damper_pos"], -1.0) * self.damper_std + self.damper_mean
            )
            zone_x[j, 5] = (
                self._opt(obs, z["reheat_pos"], -1.0) * self.reheat_std + self.reheat_mean
            )
            zone_x[j, 6] = self._opt(obs, z["airflow_sp"], 0.0) / 5.0
            zone_x[j, 7] = (self._opt(obs, a["supply_temp"], 295.0) - 295.0) / 10.0
            zone_x[j, 8] = self._opt(obs, a["pressure"], 0.0) / 1000.0
        zone_x[:, 9] = (outside - 295.0) / 10.0
        zone_x[:, 10] = hod_sin
        zone_x[:, 11] = hod_cos
        zone_x[:, 12] = comfort_now

        ahu_x = np.zeros((self.n_ahu, AHU_DIM), dtype=np.float32)
        for i, a in enumerate(self.ahu_obs):
            mask = self.zone_ahu == i
            ze = zerr[mask]
            zt = temps[mask]
            nz = max(1, len(ze))
            worst = ze[np.argmax(np.abs(ze))] if len(ze) else 0.0
            ahu_x[i, 0] = worst / 5.0
            ahu_x[i, 1] = float(np.mean(ze)) / 5.0 if len(ze) else 0.0
            ahu_x[i, 2] = float(np.mean(ze > 0)) if len(ze) else 0.0
            ahu_x[i, 3] = float(np.mean(ze < 0)) if len(ze) else 0.0
            ahu_x[i, 4] = (float(np.mean(zt)) - 295.0) / 5.0 if len(zt) else 0.0
            ahu_x[i, 5] = (self._opt(obs, a["supply_temp"], 295.0) - 295.0) / 10.0
            ahu_x[i, 6] = (self._opt(obs, a["supply_temp_sp"], 295.0) - 295.0) / 10.0
            ahu_x[i, 7] = self._opt(obs, a["pressure"], 0.0) / 1000.0
            ahu_x[i, 8] = self._opt(obs, a["pressure_sp"], 0.0) / 1000.0
            ahu_x[i, 9] = self._opt(obs, a["recirc"], 0.0)
            ahu_x[i, 10] = self._opt(obs, a["cool_req"], 0.0) / nz
            ahu_x[i, 11] = self._opt(obs, a["fan_run"], 0.0)
            ahu_x[i, 12] = (outside - 295.0) / 10.0
            ahu_x[i, 13] = hod_sin
            ahu_x[i, 14] = hod_cos
            ahu_x[i, 15] = comfort_now

        heat_sf = np.maximum(0.0, low - temps)
        cool_sf = np.maximum(0.0, temps - high)
        water_x = np.array(
            [
                float(np.mean(heat_sf)) / 4.0,
                float(np.quantile(heat_sf, 0.25)) / 4.0 if len(heat_sf) else 0.0,
                float(np.max(heat_sf)) / 4.0 if len(heat_sf) else 0.0,
                float(np.mean(heat_sf > 0)) if len(heat_sf) else 0.0,
                float(np.mean(cool_sf)) / 4.0,
                (outside - 295.0) / 10.0,
                hod_sin,
                hod_cos,
                comfort_now,
            ],
            dtype=np.float32,
        )
        return zone_x, ahu_x, water_x

    def assemble_action(self, zone_out, ahu_out, water_frac):
        """zone_out (Z,2) fractions, ahu_out (A,4) [u, pressure, recirc, run_prob],
        water_frac scalar in [0,1] -> (continuous float32, discrete int32)."""
        cont = np.zeros(self.n_cont, dtype=np.float32)
        disc = np.zeros(self.n_disc, dtype=np.int32)
        flat_zones = [z for zones in self.ahu_zones for z in zones]
        for j, z in enumerate(flat_zones):
            if z["damper_act"] is not None:
                cont[z["damper_act"]] = 2.0 * float(zone_out[j, 0]) - 1.0
            if z["reheat_act"] is not None:
                cont[z["reheat_act"]] = 2.0 * float(zone_out[j, 1]) - 1.0
        any_active = False
        for i in range(self.n_ahu):
            run = float(ahu_out[i, 3]) >= 0.5
            if run:
                cont[self.temp_indices[i]] = float(ahu_out[i, 0])
                if i < len(self.pressure_indices):
                    cont[self.pressure_indices[i]] = float(ahu_out[i, 1])
                if i < len(self.recirc_indices):
                    cont[self.recirc_indices[i]] = float(ahu_out[i, 2])
                disc[i] = 1
                any_active = True
            else:
                cont[self.temp_indices[i]] = -1.0
                if i < len(self.pressure_indices):
                    cont[self.pressure_indices[i]] = -1.0
                if i < len(self.recirc_indices):
                    cont[self.recirc_indices[i]] = 0.4
                disc[i] = 0
        if self.water_indices:
            cont[self.water_indices[0]] = 2.0 * float(water_frac) - 1.0
        if len(self.pressure_indices) > self.n_ahu:
            cont[self.pressure_indices[-1]] = 1.0 if any_active else -1.0
        if self.n_disc > 0:
            disc[self.n_disc - 1] = 1 if any_active else 0
        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(disc, 0, 1).astype(np.int32),
        }


# tiny numpy MLP, inference only, training happens in torch
def mlp_forward(params, x):
    """params: dict with W1,b1,W2,b2,W3,b3. Hidden tanh, output linear."""
    h = np.tanh(x @ params["W1"] + params["b1"])
    h = np.tanh(h @ params["W2"] + params["b2"])
    return h @ params["W3"] + params["b3"]


def load_params(npz_path):
    d = np.load(npz_path)
    out = {}
    for prefix in ("zone", "ahu", "water"):
        out[prefix] = {
            k: d[f"{prefix}_{k}"]
            for k in ("W1", "b1", "W2", "b2", "W3", "b3")
        }
    return out
