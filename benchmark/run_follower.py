"""Use released Follower inference with the native benchmark as the sole simulator."""
import argparse
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys

import numpy as np
import torch
from pogema import GridConfig, pogema_v0

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'build' / 'warehouse-benchmark'


def run(args):
    upstream = args.algorithms.resolve()
    sys.path.insert(0, str(upstream))
    from follower.follower_python import inference
    from follower.follower_python.preprocessing import follower_preprocessor

    torch.set_num_threads(1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    config = inference.FollowerInferenceConfig(
        device=args.device, path_to_weights=str(upstream / 'follower/model/follower'))
    radius = config.training_config.environment.grid_config.obs_radius

    def make_preprocessor():
        # Only the observation/action spaces are used; all movement runs in C.
        raw = pogema_v0(GridConfig(obs_radius=radius, observation_type='POMAPF'))
        return follower_preprocessor(raw, config)

    inference.make_env_func_batched = lambda *a, **kw: make_preprocessor()
    model = inference.FollowerInference(config)
    concat = make_preprocessor()
    crop = concat.env
    planner = crop.env
    map_name = 'rhcr-fulfillment' if args.layout == 'rhcr-fulfillment-192' else args.layout
    grid = np.array([list(row) for row in (DATA / f'{map_name}.map').read_text().splitlines()])
    height, width = grid.shape
    walls = np.pad(grid == '#', 1, constant_values=True)
    walls = np.pad(walls, radius - 1).astype(np.int32)
    occupied = np.zeros_like(walls)
    square = 2 * radius + 1
    wall_windows = np.lib.stride_tricks.sliding_window_view(walls, (square, square))
    agent_windows = np.lib.stride_tricks.sliding_window_view(occupied, (square, square))
    parent, child = socket.socketpair()
    with parent, child:
        proc = subprocess.Popen([str(DATA / 'warehouse'), 'external', args.layout,
                                 str(args.instances), str(args.ticks)], cwd=ROOT,
                                env=dict(os.environ, WAREHOUSE_CONTROLLER_FD=str(child.fileno())),
                                pass_fds=(child.fileno(),))
        child.close()
        try:
            with parent.makefile('rb') as link:
                while header := link.read(16):
                    n, tick, seed, native_radius = struct.unpack('=4i', header)
                    flat = np.frombuffer(link.read(8 * n), dtype=np.int32).reshape(2, n)
                    y, x = np.divmod(flat, width + 2 * native_radius)
                    y, x = y - native_radius, x - native_radius
                    pos = np.stack((y[0], x[0]), axis=-1)
                    targets = np.stack((y[1], x[1]), axis=-1)
                    if tick == 0:
                        start = pos
                        model.algo_cfg.seed = seed
                        model.reset_states()
                        planner.reset_state()
                    occupied.fill(0)
                    occupied[y[0] + radius, x[0] + radius] = 1
                    obstacles = wall_windows[y[0], x[0]].astype(np.float32)
                    agents = agent_windows[y[0], x[0]].astype(np.float32)
                    xy = (pos - start).tolist()
                    goals = (targets - start).tolist()
                    observations = [dict(obstacles=obstacles[i], agents=agents[i], xy=xy[i],
                                         target_xy=goals[i], global_xy=tuple(pos[i] + radius))
                                    for i in range(n)]
                    if tick == 0:
                        observations[0].update(after_reset=True, global_obstacles=walls)
                    inputs = concat.observation(crop.observation(planner.observation(observations)))
                    actions = model.act(inputs).astype(np.uint8)
                    assert actions.size == n and np.all(actions < 5)
                    parent.sendall(actions.tobytes())
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
        if proc.wait():
            raise SystemExit(proc.returncode)
    concat.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout')
    parser.add_argument('instances', type=int, nargs='?', default=3)
    parser.add_argument('ticks', type=int, nargs='?', default=512)
    parser.add_argument('--algorithms', type=Path, default=ROOT / 'build/pogema-benchmark/algorithms')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    run(parser.parse_args())
