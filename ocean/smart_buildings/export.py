#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile official Smart Buildings scenarios for the native Ocean simulator.

Run with the starter kit's uv environment. Python/SciPy are asset-build tools,
not dependencies of native rollouts. The companion JSON retains the original
policy metadata and the asset's source revision for reference comparisons.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

UPSTREAM_REVISION = "23a4560df0e2fe61054dd21066fa0c4b5da2c79c"
SECTIONS = (
    "solved_index capacity exposure mass_coupling mass_retained mass_gained "
    "perm_row perm_col lower_ptr lower_index lower_value upper_ptr upper_index upper_value "
    "applied_ptr applied_index applied_value sensed_ptr sensed_index sensed_value response "
    "room_ptr room_index candidate_ptr candidate_index room_order occupancy_order zone_ahu "
    "zone_parameters ahu_parameters observation_fields action_fields clock time_features "
    "convection_rng occupancy_rng"
).split()
PARAMETERS = (
    "dt initial_temp water_setpoint water_return heating_rate cooling_rate tank_capacity "
    "tank_conductance pump_head pump_efficiency header_resistance internal_gain standby_fraction "
    "occupant_heat cv_area comfort_weight energy_weight carbon_weight deviation_reference "
    "productivity_ratio occupancy_normalizer convection_probability arrival_start arrival_end "
    "departure_start departure_end arrival_probability departure_probability"
).split()
FIELD_DTYPE = np.dtype(
    [
        ("entity", "<i4"),
        ("index", "<i4"),
        ("field", "<i4"),
        ("slot", "<i4"),
        ("mean", "<f8"),
        ("scale", "<f8"),
    ]
)
ZONE_FIELDS = (
    "zone_air_temperature_sensor",
    "zone_air_heating_temperature_setpoint_sensor",
    "zone_air_cooling_temperature_setpoint_sensor",
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
    "supply_air_flowrate_setpoint",
)
AHU_FIELDS = (
    "cooling_request_count",
    "supply_air_static_pressure_setpoint",
    "supply_air_static_pressure_sensor",
    "supply_air_flowrate_setpoint",
    "supply_air_flowrate_sensor",
    "supply_air_temperature_sensor",
    "supply_air_temperature_setpoint",
    "supply_fan_run_command",
    "exhaust_fan_run_command",
    "supply_fan_speed_percentage_command",
    "discharge_fan_speed_percentage_command",
    "outside_air_flowrate_sensor",
    "supervisor_run_command",
    "recirculation_percentage_command",
    "outside_air_temperature_sensor",
)
WATER_FIELDS = (
    "supply_water_temperature_setpoint",
    "supply_water_temperature_sensor",
    "heating_request_count",
    "supervisor_run_command",
    "run_status",
    "differential_pressure_setpoint",
    "differential_pressure_sensor",
)


class Header(ctypes.LittleEndianStructure):
    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint32),
        ("endian", ctypes.c_uint32),
        ("count", ctypes.c_int32 * 16),
        ("offset", ctypes.c_uint64 * len(SECTIONS)),
        ("parameter", ctypes.c_double * len(PARAMETERS)),
    ]


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter-kit", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--config", type=Path, help="config.gin, relative to starter kit or absolute"
    )
    selection.add_argument(
        "--all", action="store_true", help="Compile every shipped training scenario"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    starter, output = args.starter_kit.resolve(), args.output.resolve()
    if args.all:
        root = starter / "smart_buildings/training_scenarios"
        groups = [
            (config, output / f"{config.parent.parent.name}_{config.parent.name}.puf")
            for config in sorted(root.glob("*/*/config.gin"))
        ]
        assert groups, f"No training scenarios under {root}"
    else:
        groups = [
            (
                (args.config if args.config.is_absolute() else starter / args.config).resolve(),
                output,
            )
        ]
    sys.path.insert(0, str(starter))
    os.chdir(starter)
    from numba import _helperlib
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.smart_control.environment import environment
    from smart_buildings.smart_control.simulator.boiler import Boiler
    from smart_buildings.smart_control.utils import conversion_utils, regression_building_utils

    revision = subprocess.check_output(
        ["git", "-C", str(starter), "rev-parse", "HEAD"], text=True
    ).strip()
    for config, destination in groups:
        env = load_hybrid_environment(config)
        env.metrics_path = None
        # The official evaluator sets this private attribute. Preserve that exact
        # behavior: the observation path currently reads the separate public value.
        env._occupancy_normalization_constant = 125.0
        sim = env.building.simulator
        building, solver, hvac = sim.building, sim._solver, sim.hvac
        occupancy = env.building.occupancy
        hws, convection = hvac.hot_water_system, building._convection_simulator
        boiler = hws._heat_source
        assert isinstance(boiler, Boiler), (
            "The competition generator uses Boiler; this compiler requires that heat source"
        )
        assert convection._distance != -1 or convection.p != 1, (
            "Use the competition's distance-bounded convection, not CPython's full-room shuffle"
        )
        vav_ids = list(hvac.vavs)
        vavs = list(hvac.vavs.values())
        zone_names = []
        for v_id in vav_ids:
            zones = list(hvac.get_zones_for_vav(v_id))
            assert len(zones) == 1, "The competition action contract requires one VAV per zone"
            zone_names.append(zones[0])
        zone_lookup = {name: i for i, name in enumerate(zone_names)}
        assert len(zone_lookup) == len(zone_names), (
            "A competition zone must have exactly one VAV"
        )
        assert sim._coupled_vavs == vav_ids, (
            "Air-side solver terms must match the competition VAVs"
        )
        ahus = list(hvac.air_handler.ahus)
        ahu_names = [a.device_id() for a in ahus]
        n, nz, na = len(solver._solved), len(vavs), len(ahus)
        nsteps = int(env.steps_per_episode)
        arrays = {}
        convection_index, convection_state = _helperlib.rnd_get_state(
            _helperlib.rnd_get_np_state_ptr()
        )
        occupancy_state = occupancy._random_state.get_state()
        arrays["convection_rng"] = np.array([convection_index, *convection_state], dtype="<u4")
        arrays["occupancy_rng"] = np.array([occupancy_state[2], *occupancy_state[1]], dtype="<u4")

        params = dict(
            dt=sim.time_step_sec,
            initial_temp=float(building.temp.flat[0]),
            water_setpoint=boiler._init_supply_water_temperature_setpoint,
            water_return=boiler._init_return_water_temperature_sensor,
            heating_rate=boiler._heating_rate if boiler._has_tank else 0.0,
            cooling_rate=boiler._cooling_rate if boiler._has_tank else 0.0,
            tank_capacity=boiler._water_capacity,
            tank_conductance=boiler.compute_thermal_dissipation_rate(300.0, 299.0),
            pump_head=hws.water_pump_differential_head,
            pump_efficiency=hws._pump._water_pump_efficiency,
            header_resistance=hws._header_resistance,
            internal_gain=sim._internal_gain_w_per_m2,
            standby_fraction=sim._internal_gain_standby_fraction,
            occupant_heat=sim._occupant_sensible_heat_w,
            cv_area=(building.cv_size_cm / 100.0) ** 2,
            comfort_weight=env.reward_function.productivity_weight,
            energy_weight=env.reward_function.energy_cost_weight,
            carbon_weight=env.reward_function.carbon_emission_weight,
            deviation_reference=env.reward_function._productivity_deviation_ref,
            productivity_ratio=env.reward_function._max_productivity_personhour_usd
            / (
                env.reward_function._max_productivity_personhour_usd
                - env.reward_function._min_productivity_personhour_usd
            ),
            occupancy_normalizer=env.occupancy_normalization_constant,
            convection_probability=convection.p if convection.distance else 0.0,
            arrival_start=occupancy.earliest_expected_arrival_hour,
            arrival_end=occupancy.latest_expected_arrival_hour,
            departure_start=occupancy.earliest_expected_departure_hour,
            departure_end=occupancy.latest_expected_departure_hour,
            arrival_probability=2.0
            * sim.time_step_sec
            / (
                (occupancy.latest_expected_arrival_hour - occupancy.earliest_expected_arrival_hour)
                * 3600
            ),
            departure_probability=2.0
            * sim.time_step_sec
            / (
                (
                    occupancy.latest_expected_departure_hour
                    - occupancy.earliest_expected_departure_hour
                )
                * 3600
            ),
        )
        arrays["zone_ahu"] = np.array(
            [ahu_names.index(v.air_handler.device_id()) for v in vavs], dtype="<i4"
        )
        arrays["zone_parameters"] = np.array(
            [
                [
                    v.max_air_flow_rate,
                    v._reheat_max_water_flow_factor,
                    v._max_air_flow_static_pressure,
                    v.min_damper_setting,
                    v._max_discharge_air_temperature,
                    v.zone_air_heating_temperature_setpoint,
                    v.zone_air_cooling_temperature_setpoint,
                ]
                for v in vavs
            ],
            dtype="<f8",
        )
        arrays["ahu_parameters"] = np.array(
            [
                [
                    a.recirculation,
                    a.supply_air_temperature_setpoint,
                    a._fan_static_pressure,
                    a.fan_efficiency,
                    a.max_air_flow_rate,
                    a._min_supply_air_static_pressure,
                    a._max_recirculation,
                    a._cooling_cop,
                ]
                for a in ahus
            ],
            dtype="<f8",
        )

        room_indices, room_ptr, cand_indices, cand_ptr = [], [0], [], [0]
        for zone in zone_names:
            coords = building.room_dict[zone]
            cvs, ptr, idx = convection._room_arrays(
                zone, coords, convection.distance, convection.distance == -1
            )
            flat = cvs[:, 0] * building.temp.shape[1] + cvs[:, 1]
            base = len(room_indices)
            room_indices.extend(flat)
            for j in range(len(cvs)):
                candidates = (
                    np.arange(len(cvs)) if convection.distance == -1 else idx[ptr[j] : ptr[j + 1]]
                )
                cand_indices.extend(base + candidates)
                cand_ptr.append(len(cand_indices))
            room_ptr.append(len(room_indices))
        arrays["room_ptr"] = np.array(room_ptr, dtype="<i4")
        arrays["room_index"] = np.array(room_indices, dtype="<i4")
        arrays["candidate_ptr"] = np.array(cand_ptr, dtype="<i4")
        arrays["candidate_index"] = np.array(cand_indices, dtype="<i4")
        arrays["room_order"] = np.array(
            [zone_lookup[z] for z in building.room_dict if z in zone_lookup], dtype="<i4"
        )
        arrays["occupancy_order"] = np.array(
            [zone_lookup[z.zone_id] for z in env.building.zones], dtype="<i4"
        )
        assert len(arrays["occupancy_order"]) == nz, (
            "Occupancy metadata does not cover exactly the physical zones"
        )

        h = sim.weather_controller.get_air_convection_coefficient(sim.current_timestamp)
        solver.solve(
            building.temp,
            np.zeros_like(building.temp),
            sim.weather_controller.get_current_temp(sim.current_timestamp),
            h,
        )
        lu = solver._factorization
        solver._add_air_side(lu, np.zeros(n), np.zeros(nz), np.zeros(nz))
        for name, values in (
            ("solved_index", solver._solved),
            ("perm_row", lu.perm_r),
            ("perm_col", lu.perm_c),
        ):
            arrays[name] = np.asarray(values, dtype="<i4")
        for name, values in (
            ("capacity", solver._capacitance_rate),
            ("exposure", solver._dirichlet_conductance + solver.ambient_conductance(h)),
            ("mass_coupling", solver._mass_coupling),
            ("mass_retained", solver._mass_retained),
            ("mass_gained", solver._mass_gained),
            ("response", solver._sensed_response),
        ):
            arrays[name] = np.asarray(values, dtype="<f8")
        for name, matrix in (
            ("lower", lu.L.tocsr()),
            ("upper", lu.U.tocsr()),
            ("applied", solver._applied.tocsc()),
            ("sensed", solver._sensed.tocsr()),
        ):
            matrix.sort_indices()
            arrays[name + "_ptr"] = np.asarray(matrix.indptr, dtype="<i4")
            arrays[name + "_index"] = np.asarray(matrix.indices, dtype="<i4")
            arrays[name + "_value"] = np.asarray(matrix.data, dtype="<f8")
        # Both coupling matrices have one entry for every room CV, including
        # explicitly retained zero applied weights. Their lengths are in the ptrs.

        aux_names = list(env._auxiliary_features)
        observations = []
        for slot, name in enumerate(env.field_names):
            if name in aux_names:
                observations.append((3, 0, aux_names.index(name), slot, 0.0, 1.0))
                continue
            device, field = env.id_map.inv[name]
            norm = env.observation_normalizer._get_normalization_constants(field)
            scale = np.sqrt(norm.sample_variance) if norm.sample_variance > 0 else 0.0
            if device in vav_ids:
                entity, index, fi = 0, vav_ids.index(device), ZONE_FIELDS.index(field)
            elif device == hws.device_id():
                entity, index, fi = 2, 0, WATER_FIELDS.index(field)
            else:
                matches = [
                    (j, field[len(a) + 1 :])
                    for j, a in enumerate(ahu_names)
                    if field.startswith(a + "_")
                ]
                assert device == hvac.air_handler.device_id() and len(matches) == 1, (
                    f"Unknown observable {device}/{field}"
                )
                index, local_field = matches[0]
                entity, fi = 1, AHU_FIELDS.index(local_field)
            observations.append((entity, index, fi, slot, norm.sample_mean, scale))
        arrays["observation_fields"] = np.array(observations, dtype=FIELD_DTYPE)

        actions, ci, di = [], 0, 0
        for device, field in env._device_action_tuples:
            discrete = "run_command" in field
            slot = di if discrete else na + 1 + ci
            di += int(discrete)
            ci += int(not discrete)
            norm = env.action_normalizers[field]
            assert norm.min_normalized_value == -1 and norm.max_normalized_value == 1, (
                "Competition actions must be normalized to [-1, 1]"
            )
            if device in vav_ids:
                entity, index = 0, vav_ids.index(device)
                fi = 4 if field == "supply_air_damper_percentage_command" else 5
            elif device == hws.device_id():
                entity, index = 2, 0
                fi = {
                    "supervisor_run_command": 0,
                    "supply_water_temperature_setpoint": 1,
                    "differential_pressure_setpoint": 2,
                }[field]
            else:
                matches = [
                    (j, field[len(a) + 1 :])
                    for j, a in enumerate(ahu_names)
                    if field.startswith(a + "_")
                ]
                assert len(matches) == 1, f"Unknown actuator {device}/{field}"
                entity = 1
                index, local_field = matches[0]
                fi = {
                    "supervisor_run_command": 0,
                    "supply_air_temperature_setpoint": 1,
                    "supply_air_static_pressure_setpoint": 2,
                    "recirculation_percentage_command": 3,
                }[local_field]
            actions.append(
                (
                    entity,
                    index,
                    fi,
                    slot,
                    norm.min_native_value,
                    norm.max_native_value - norm.min_native_value,
                )
            )
        arrays["action_fields"] = np.array(actions, dtype=FIELD_DTYPE)
        assert di == na + 1 and ci == 3 * na + 2 + 2 * nz, (
            "Unexpected competition action dimensions"
        )

        clock, time_features = [], []
        original_time = sim.current_timestamp
        reward = env.reward_function
        for step in range(-1, nsteps + 2):
            ts = original_time + pd.Timedelta(step * sim.time_step_sec, unit="s")
            assert sim.weather_controller.get_air_convection_coefficient(ts) == h, (
                "Competition assets require a time-invariant exterior convection coefficient"
            )
            sim._current_timestamp = ts
            low, high = hvac.schedule.get_temperature_window(ts)
            local = (
                ts.tz_localize(occupancy.time_zone, nonexistent="shift_forward", ambiguous=True)
                if ts.tz is None
                else ts.tz_convert(occupancy.time_zone)
            )
            work_day = conversion_utils.is_work_day(
                pd.Timestamp(year=local.year, month=local.month, day=local.day)
            )
            start = conversion_utils.proto_to_pandas_timestamp(
                conversion_utils.pandas_to_proto_timestamp(ts)
            )
            end = start + pd.Timedelta(sim.time_step_sec, unit="s")
            ec, gc = reward._electricity_energy_cost, reward._natural_gas_energy_cost
            cost_den = ec.cost(start, end, reward._max_electricity_rate) + gc.cost(
                start, end, reward._max_natural_gas_rate
            )
            carbon_den = ec.carbon(start, end, reward._max_electricity_rate) + gc.carbon(
                start, end, reward._max_natural_gas_rate
            )
            comfort = env.building.is_comfort_mode(ts)
            soon = env.building.is_comfort_mode(ts + pd.Timedelta(hours=1))
            clock.append(
                [
                    sim.weather_controller.get_current_temp(ts),
                    low,
                    high,
                    comfort,
                    soon,
                    local.hour,
                    work_day,
                    1.0 if comfort else sim._internal_gain_standby_fraction,
                    ec.cost(start, end, 1.0) / cost_den if cost_den else 0.0,
                    gc.cost(start, end, 1.0) / cost_den if cost_den else 0.0,
                    ec.carbon(start, end, 1.0) / carbon_den if carbon_den else 0.0,
                    gc.carbon(start, end, 1.0) / carbon_den if carbon_den else 0.0,
                ]
            )
            features = {}
            for number, interval, label in (
                (
                    env._num_hod_features,
                    conversion_utils.TimeIntervalEnum.HOUR_OF_DAY,
                    environment.HOD_LABEL,
                ),
                (
                    env._num_dow_features,
                    conversion_utils.TimeIntervalEnum.DAY_OF_WEEK,
                    environment.DOW_LABEL,
                ),
            ):
                rad = conversion_utils.get_radian_time(ts, interval)
                features.update(
                    {
                        f"{k[0]}_{k[1]}": v
                        for k, v in regression_building_utils.expand_time_features(
                            number, rad, label
                        ).items()
                    }
                )
            features[environment.COMFORT_MODE_NOW], features[environment.COMFORT_MODE_SOON] = (
                comfort,
                soon,
            )
            features[environment.NUM_OCCUPANTS] = (
                0.0  # Filled by the native stochastic occupancy model.
            )
            time_features.append([features[name] for name in aux_names])
        sim._current_timestamp = original_time
        arrays["clock"] = np.array(clock, dtype="<f8")
        arrays["time_features"] = np.array(time_features, dtype="<f4")
        metadata = create_building_meta_data(env, config.parent)
        metadata.update(
            {
                "upstream_revision": revision,
                "ported_revision": UPSTREAM_REVISION,
                "scenario": str(config.relative_to(starter)),
                "vav_ids": vav_ids,
                "zone_names": zone_names,
                "ahu_ids": ahu_names,
                "aux_names": aux_names,
                "occupancy_aux_index": aux_names.index(environment.NUM_OCCUPANTS),
                "header_size": ctypes.sizeof(Header),
            }
        )
        counts = [
            building.temp.size,
            n,
            nz,
            na,
            nsteps,
            len(env.field_names),
            len(aux_names),
            len(cand_indices),
            len(arrays["lower_value"]),
            len(arrays["upper_value"]),
            len(room_indices),
            occupancy.zone_assignment,
            *building.temp.shape,
            len(actions),
            metadata["occupancy_aux_index"],
        ]

        header = Header()
        header.magic = 0x3130304253465550
        header.version, header.endian = 1, 0x01020304
        header.count[:] = counts
        header.parameter[:] = [params[name] for name in PARAMETERS]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / destination.name
            with staged.open("w+b") as f:
                f.write(bytes(header))
                for i, name in enumerate(SECTIONS):
                    f.write(b"\0" * ((-f.tell()) % 8))
                    header.offset[i] = f.tell()
                    f.write(memoryview(np.ascontiguousarray(arrays[name])).cast("B"))
                f.seek(0)
                f.write(bytes(header))
            staged.replace(destination)
        destination.with_suffix(".json").write_text(json.dumps(metadata, default=json_value) + "\n")
        print(
            f"Exported {destination}: {destination.stat().st_size / 1e6:.1f} MB; "
            f"{counts[2]} zones, {counts[3]} AHUs, {counts[1]} thermal unknowns",
            flush=True,
        )
        del env, sim, building, solver, convection, lu, clock, time_features

    directory = output if args.all else output.parent
    counts = []
    for scene in sorted(directory.glob("*.puf")):
        with scene.open("rb") as f:
            header = Header.from_buffer_copy(f.read(ctypes.sizeof(Header)))
        assert header.magic == 0x3130304253465550 and header.version == 1, (
            f"{scene}: not a native Smart Buildings asset"
        )
        counts.append(list(header.count))
    zones, ahus, aux = (max(c[i] for c in counts) for i in (2, 3, 6))
    heads = [1] * (ahus + 1 + 3 * ahus + 2 + 2 * zones)
    (directory / "layout.h").write_text(
        "// Generated by ocean/smart_buildings/export.py; "
        "rebuild policies after dimensions change.\n"
        "#ifndef PUFFER_SMART_BUILDINGS_LAYOUT_H\n#define PUFFER_SMART_BUILDINGS_LAYOUT_H\n"
        f"#define SB_MAX_ZONES {zones}\n#define SB_MAX_AHUS {ahus}\n#define SB_MAX_AUX {aux}\n"
        "#define ACT_SIZES {" + ", ".join(map(str, heads)) + "}\n#endif\n"
    )


if __name__ == "__main__":
    main()
