#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare native rollouts against the official simulator, including its grid.

Use the starter kit's uv environment. Compile native.c as a shared library and
pass it with --library. No mocked dynamics or learned policy are involved.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


class NativeBuilding:
    def __init__(self, library: Path, scene: Path, seed: int = 0):
        self.lib = ctypes.CDLL(str(library.resolve()))
        ptr, f32ptr, f64ptr = (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        )
        for name, result, arguments in (
            ("open", ptr, [ctypes.c_char_p, ctypes.c_uint32]),
            ("close", None, [ptr]),
            ("reset", None, [ptr]),
            ("step", ctypes.c_int, [ptr, f32ptr]),
            ("count", ctypes.c_int, [ptr, ctypes.c_int]),
            ("timestep", ctypes.c_int, [ptr]),
            ("observations", f32ptr, [ptr]),
            ("temperatures", f64ptr, [ptr]),
            ("mass_temperatures", f64ptr, [ptr]),
            ("reward", ctypes.c_double, [ptr]),
            ("error", ctypes.c_char_p, [ptr]),
        ):
            function = getattr(self.lib, "puf_sb_" + name)
            function.restype, function.argtypes = result, arguments
        self.state = self.lib.puf_sb_open(os.fsencode(scene.resolve()), seed)
        self.counts = [self.lib.puf_sb_count(self.state, i) for i in range(16)]
        self.observation = np.ctypeslib.as_array(
            self.lib.puf_sb_observations(self.state), shape=(self.counts[5],)
        )
        self.temperature = np.ctypeslib.as_array(
            self.lib.puf_sb_temperatures(self.state), shape=(self.counts[0],)
        )
        self.mass = np.ctypeslib.as_array(
            self.lib.puf_sb_mass_temperatures(self.state), shape=(self.counts[1],)
        )

    def close(self):
        if self.state:
            self.lib.puf_sb_close(self.state)
            self.state = None

    def reset(self):
        self.lib.puf_sb_reset(self.state)
        return self.observation

    def step(self, action):
        packed = np.concatenate((action["discrete_action"], action["continuous_action"])).astype(
            np.float32
        )
        result = self.lib.puf_sb_step(
            self.state, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        if result < 0:
            raise RuntimeError(self.lib.puf_sb_error(self.state).decode())
        return self.observation, self.lib.puf_sb_reward(self.state), bool(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter-kit", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument(
        "--policy",
        choices=["pid_water", "pid", "all_off", "bang_bang", "fixed_setpoint", "random"],
        default="pid_water",
    )
    parser.add_argument(
        "--reset-at", type=int, default=0, help="Also compare mid-rollout resets without reseeding"
    )
    args = parser.parse_args()
    starter, scene, library = (
        args.starter_kit.resolve(),
        args.scene.resolve(),
        args.library.resolve(),
    )
    metadata = json.loads(scene.with_suffix(".json").read_text())
    sys.path.insert(0, str(starter))
    os.chdir(starter)
    from smart_buildings.evaluate import (
        POLICY_MAP,
        create_building_meta_data,
        load_hybrid_environment,
    )

    config = starter / metadata["scenario"]
    env = load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, config.parent)
    if list(env.field_names) != metadata["observation_field_names"]:
        raise AssertionError("Scenario observation fields changed since asset compilation")
    policy = None if args.policy == "random" else POLICY_MAP[args.policy](meta, env.action_spec())
    rng = np.random.default_rng(773)
    native = NativeBuilding(library, scene)
    reference_obs, _ = env.reset()
    maximum = {"observation": 0.0, "temperature_K": 0.0, "mass_K": 0.0, "reward": 0.0}
    native_seconds = reference_seconds = 0.0

    def check(observation, reward=None):
        pairs = (
            ("observation", native.observation, observation, 2e-5, 1e-6),
            (
                "temperature_K",
                native.temperature,
                env.building.simulator.building.temp.ravel(),
                1e-6,
                0,
            ),
            ("mass_K", native.mass, env.building.simulator._solver._mass_temp, 1e-6, 0),
        )
        for name, actual, expected, atol, rtol in pairs:
            maximum[name] = max(maximum[name], float(np.max(np.abs(actual - expected))))
            try:
                np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            except AssertionError as error:
                index = int(np.argmax(np.abs(actual - expected)))
                label = env.field_names[index] if name == "observation" else str(index)
                raise AssertionError(
                    f"{name} mismatch at step {native.lib.puf_sb_timestep(native.state)}, {label}: "
                    f"native={actual[index]!r}, reference={expected[index]!r}\n{error}"
                ) from error
        if reward is not None:
            delta = abs(native.lib.puf_sb_reward(native.state) - reward)
            maximum["reward"] = max(maximum["reward"], delta)
            np.testing.assert_allclose(
                native.lib.puf_sb_reward(native.state), reward, atol=3e-6, rtol=1e-6
            )

    try:
        check(reference_obs)
        for step in range(args.steps):
            if args.reset_at and step == args.reset_at:
                native.reset()
                reference_obs, _ = env.reset()
                check(reference_obs)
                if policy is not None:
                    policy = POLICY_MAP[args.policy](meta, env.action_spec())
            if policy is None:
                # Boundary commands, heterogeneous zones, and independent run bits.
                action = {
                    "discrete_action": rng.integers(0, 2, native.counts[3] + 1, dtype=np.int32),
                    "continuous_action": rng.choice(
                        np.array([-1.0, -0.8, 0.0, 0.7, 1.0], dtype=np.float32),
                        3 * native.counts[3] + 2 + 2 * native.counts[2],
                    ),
                }
            else:
                action = policy.get_action(reference_obs)
            begin = time.perf_counter()
            _, _, done = native.step(action)
            native_seconds += time.perf_counter() - begin
            begin = time.perf_counter()
            reference_obs, reward, terminated, truncated, _ = env.step(action)
            reference_seconds += time.perf_counter() - begin
            check(reference_obs, reward)
            if done != bool(terminated or truncated):
                raise AssertionError(f"Terminal mismatch at step {step + 1}")
            if done and step + 1 != args.steps:
                raise AssertionError("Requested rollout extends beyond the reference terminal")
        print(
            json.dumps(
                {
                    "scenario": metadata["scenario"],
                    "policy": args.policy,
                    "steps": args.steps,
                    "max_absolute_error": maximum,
                    "native_seconds": native_seconds,
                    "reference_seconds": reference_seconds,
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        native.close()
        env.close()


if __name__ == "__main__":
    main()
