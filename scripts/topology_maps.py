#!/usr/bin/env python3
"""Seeded MAPF topology sketches; exports native maps/tasks and a PNG gallery.

Requires numpy and Pillow. Room-graph metrics are not free-cell graph metrics.
Connected maps and reachable goals do not certify joint MAPF feasibility.
"""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FAMILIES = (
    ("tree", "Random spanning tree", "No alternate room routes; retreat and yielding"),
    ("braid", "Braided lattice", "Many cycles; alternative routes and load balancing"),
    ("cut", "Two lobes / one cut", "Rich local connectivity, one compulsory crossing"),
    ("hierarchy", "Hierarchical separators", "Nested bottlenecks at multiple spatial scales"),
    ("necklace", "Ring of communities", "Dense local regions, sparse inter-region connections"),
    ("annulus", "Annular network", "A large obstacle hole and competing detours"),
)
BACKGROUND = (19, 23, 25)
FLOOR = (32, 47, 51)
WALL = (125, 177, 189)
TEAL = (83, 201, 170)
PINK = (232, 105, 151)
TEXT = (222, 234, 236)
MUTED = (148, 171, 177)


def spanning_edges(nodes, candidates, rng, extra):
    parent = {v: v for v in nodes}

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    shuffled = list(candidates)
    rng.shuffle(shuffled)
    edges, remaining = set(), []
    for u, v in shuffled:
        a, b = root(u), root(v)
        if a != b:
            parent[a] = b
            edges.add((u, v))
        else:
            remaining.append((u, v))
    assert len(edges) == len(nodes) - 1
    edges.update(e for e in remaining if rng.random() < extra)
    return edges


def room_graph(family, side, seed, extra):
    rng = random.Random(seed)
    nodes = [(y, x) for y in range(side) for x in range(side)]
    if family == "annulus":
        lo, hi = side // 3, side - side // 3
        nodes = [p for p in nodes if not (lo <= p[0] < hi and lo <= p[1] < hi)]
    present = set(nodes)
    candidates = [(u, v) for u in nodes for v in ((u[0], u[1] + 1), (u[0] + 1, u[1]))
                  if v in present]
    if family in ("tree", "braid", "annulus"):
        edges = spanning_edges(nodes, candidates, rng, 0 if family == "tree" else extra)
        if family == "annulus":
            edges.update((u, v) for u, v in candidates if
                         (u[0] == v[0] and u[0] in (0, side - 1)) or
                         (u[1] == v[1] and u[1] in (0, side - 1)))
        return nodes, sorted(edges)
    if family == "hierarchy":
        edges = set()

        def partition(group):
            ys, xs = zip(*group)
            if max(ys) - min(ys) <= 1 and max(xs) - min(xs) <= 1:
                edges.update(e for e in candidates if e[0] in group and e[1] in group)
                return
            axis = 0 if max(ys) - min(ys) > max(xs) - min(xs) else 1
            values = sorted({p[axis] for p in group})
            # Balanced random separators, rather than single-cell slivers.
            cut = rng.choice(values[max(1, len(values) // 3):len(values) - len(values) // 3])
            a = {p for p in group if p[axis] < cut}
            b = group - a
            partition(a)
            partition(b)
            edges.add(rng.choice([e for e in candidates if
                                  (e[0] in a and e[1] in b) or
                                  (e[0] in b and e[1] in a)]))

        partition(present)
        return nodes, sorted(edges)
    mid = side // 2
    labels = {p: (p[1] >= mid) if family == "cut" else
              2 * (p[0] >= mid) + (p[1] >= mid) for p in nodes}
    edges = set()
    for label in sorted(set(labels.values())):
        group = {p for p in nodes if labels[p] == label}
        edges.update(spanning_edges(group, [e for e in candidates if
                     e[0] in group and e[1] in group], rng, extra))
    pairs = [(0, 1)] if family == "cut" else [(0, 1), (1, 3), (2, 3), (0, 2)]
    for a, b in pairs:
        edges.add(rng.choice([e for e in candidates if
                             {labels[e[0]], labels[e[1]]} == {a, b}]))
    return nodes, sorted(edges)


def graph_metrics(nodes, edges):
    index = {v: i for i, v in enumerate(nodes)}
    adjacency = [[] for _ in nodes]
    matrix = np.zeros((len(nodes), len(nodes)))
    for u, v in edges:
        a, b = index[u], index[v]
        adjacency[a].append(b)
        adjacency[b].append(a)
        matrix[a, b] = matrix[b, a] = 1
    seen, low, bridges, articulations = {}, {}, [], set()

    def visit(u, parent):
        seen[u] = low[u] = len(seen)
        children = 0
        for v in adjacency[u]:
            if v == parent:
                continue
            if v in seen:
                low[u] = min(low[u], seen[v])
                continue
            children += 1
            visit(v, u)
            low[u] = min(low[u], low[v])
            if low[v] > seen[u]:
                bridges.append([nodes[u], nodes[v]])
            if parent != -1 and low[v] >= seen[u]:
                articulations.add(u)
        if parent == -1 and children > 1:
            articulations.add(u)

    visit(0, -1)
    assert len(seen) == len(nodes)
    inverse = 1 / np.sqrt(matrix.sum(axis=1))
    laplacian = np.eye(len(nodes)) - inverse[:, None] * matrix * inverse[None, :]
    return {"rooms": len(nodes), "edges": len(edges),
            "cycle_rank": len(edges) - len(nodes) + 1,
            "bridges": bridges, "articulation_rooms": len(articulations),
            "normalized_laplacian_lambda2": float(np.linalg.eigvalsh(laplacian)[1])}


def carve(nodes, edges, side, seed, corridor_width):
    rng = random.Random(seed)
    pitch, margin = 10, 6
    size = 2 * margin + (side - 1) * pitch + 1
    owner = np.full((size, size), -1, dtype=int)
    centers = [(margin + y * pitch, margin + x * pitch) for y, x in nodes]
    index = {v: i for i, v in enumerate(nodes)}
    for i, (y, x) in enumerate(centers):
        ry, rx = rng.randint(2, 3), rng.randint(2, 3)
        owner[y - ry:y + ry + 1, x - rx:x + rx + 1] = i
    endpoints = {}
    for number, (u, v) in enumerate(edges, len(nodes)):
        a, b = index[u], index[v]
        endpoints[number] = {a, b}
        y1, x1 = centers[a]
        y2, x2 = centers[b]
        half = corridor_width // 2
        for y in range(min(y1, y2) - half, max(y1, y2) + half + 1):
            for x in range(min(x1, x2) - half, max(x1, x2) + half + 1):
                previous = owner[y, x]
                assert previous == -1 or previous in (a, b, number)
                if previous == -1:
                    owner[y, x] = number
    # Detect unintended room contacts / corridor shortcuts in the carved grid.
    for y, x in np.argwhere(owner >= 0):
        a = int(owner[y, x])
        for dy, dx in ((0, 1), (1, 0)):
            b = int(owner[y + dy, x + dx])
            if b < 0 or a == b:
                continue
            assert (a >= len(nodes) and b in endpoints[a]) or (
                b >= len(nodes) and a in endpoints[b])
    return owner, centers


def distances(free, start):
    result = {start: 0}
    queue = deque([start])
    while queue:
        y, x = queue.popleft()
        for p in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if p in free and p not in result:
                result[p] = result[(y, x)] + 1
                queue.append(p)
    return result


def demand(owner, room_count, count, seed, cross_fraction):
    rng = random.Random(seed)
    room_cells = [tuple(map(int, p)) for p in np.argwhere((owner >= 0) & (owner < room_count))]
    mid = owner.shape[1] // 2
    halves = [[p for p in room_cells if (p[1] >= mid) == right] for right in (False, True)]
    starts = rng.sample(halves[0], count // 2) + rng.sample(halves[1], count // 2)
    used = set(starts)
    crossing_per_side = round(count // 2 * cross_fraction)
    goals = []
    for i, start in enumerate(starts):
        side = int(start[1] >= mid)
        crossing = i % (count // 2) < crossing_per_side
        candidates = [p for p in halves[side ^ crossing] if p not in used]
        goal = rng.choice(candidates)
        goals.append(goal)
        used.add(goal)
    return starts, goals, 2 * crossing_per_side


def render_map(owner, starts, goals):
    scale = 5
    pixels = np.empty((*owner.shape, 3), dtype=np.uint8)
    pixels[:] = WALL
    pixels[owner >= 0] = FLOOR
    image = Image.fromarray(pixels).resize((owner.shape[1] * scale, owner.shape[0] * scale),
                                         Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for i, ((y, x), (gy, gx)) in enumerate(zip(starts, goals)):
        color = TEAL if i < len(starts) // 2 else PINK
        cx, cy = (x + .5) * scale, (y + .5) * scale
        tx, ty = (gx + .5) * scale, (gy + .5) * scale
        draw.ellipse((tx - 3, ty - 3, tx + 3, ty + 3), outline=color, width=1)
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=color)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demand-seed", type=int, default=2027)
    parser.add_argument("--side", type=int, default=8, help="Room lattice side, 6 through 16")
    parser.add_argument("--agents", type=int, default=32)
    parser.add_argument("--extra-edges", type=float, default=.55)
    parser.add_argument("--cross-demand", type=float, default=1.0)
    parser.add_argument("--corridor-width", type=int, choices=(1, 3), default=1)
    parser.add_argument("--family", choices=[f[0] for f in FAMILIES] + ["all"], default="all")
    parser.add_argument("--output", type=Path, default=Path("build/topology"))
    args = parser.parse_args()
    assert 6 <= args.side <= 16
    assert args.agents > 0 and args.agents % 2 == 0
    assert 0 <= args.extra_edges <= 1 and 0 <= args.cross_demand <= 1
    args.output.mkdir(parents=True, exist_ok=True)
    fonts = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    title_font = ImageFont.truetype(str(fonts), 22) if fonts.exists() else ImageFont.load_default()
    small_font = ImageFont.truetype(str(fonts), 15) if fonts.exists() else ImageFont.load_default()
    families = [f for f in FAMILIES if args.family in ("all", f[0])]
    gallery = Image.new("RGB", (1440, 80 + 570 * ((len(families) + 2) // 3)), BACKGROUND)
    draw = ImageDraw.Draw(gallery)
    draw.text((24, 15), f"TOPOLOGY LAB  /  map seed {args.seed}  /  demand seed {args.demand_seed}",
              font=title_font, fill=TEXT)
    draw.text((24, 47), "Filled dots = starts; rings = goals. Teal/pink = opposing groups. Geometry is exported as native grids.",
              font=small_font, fill=MUTED)
    for i, (family, title, description) in enumerate(families):
        nodes, edges = room_graph(family, args.side, args.seed, args.extra_edges)
        metrics = graph_metrics(nodes, edges)
        owner, centers = carve(nodes, edges, args.side, args.seed ^ 0xBEEF, args.corridor_width)
        free = {tuple(map(int, p)) for p in np.argwhere(owner >= 0)}
        assert len(distances(free, min(free))) == len(free)
        starts, goals, crossing = demand(owner, len(nodes), args.agents,
                                        args.demand_seed, args.cross_demand)
        lengths = [distances(free, s)[g] for s, g in zip(starts, goals)]
        rows = ["".join("." if value >= 0 else "#" for value in row) for row in owner]
        map_text = "\n".join(rows) + "\n"
        map_path = args.output / f"{family}.map"
        map_path.write_text(map_text)
        coordinates = lambda points: ",".join(str(v) for p in points for v in p)
        task = (f"[env]\nmap_path = {map_path.resolve()}\nwidth = {owner.shape[1]}\n"
                f"height = {owner.shape[0]}\nnum_agents = {args.agents}\n"
                f"max_episode_steps = 1024\ncollision_system = 0\non_target = 0\n"
                f"agents_xy = {coordinates(starts)}\ntargets_xy = {coordinates(goals)}\n")
        (args.output / f"{family}.ini").write_text(task)
        record = {"family": family, "map_seed": args.seed, "demand_seed": args.demand_seed,
                  "side": args.side, "extra_edges": args.extra_edges,
                  "corridor_width": args.corridor_width, "graph": metrics,
                  "room_vertices": nodes, "room_edges": edges, "room_centers": centers,
                  "grid_shape": owner.shape, "free_cells": len(free),
                  "map_sha256": hashlib.sha256(map_text.encode()).hexdigest(),
                  "agents": args.agents, "crossing_trips": crossing,
                  "mean_independent_shortest_path": sum(lengths) / len(lengths),
                  "starts": starts, "goals": goals,
                  "joint_feasibility": "not certified"}
        (args.output / f"{family}.json").write_text(json.dumps(record, indent=2) + "\n")
        preview = render_map(owner, starts, goals)
        preview.save(args.output / f"{family}.png")
        preview.thumbnail((432, 432), Image.Resampling.NEAREST)
        x, y = 24 + i % 3 * 480, 88 + i // 3 * 570
        draw.text((x, y), title, font=title_font, fill=TEXT)
        gallery.paste(preview, (x, y + 34))
        baseline = y + 34 + 432
        draw.text((x, baseline + 7), description, font=small_font, fill=MUTED)
        draw.text((x, baseline + 30),
                  f"room graph: cycles {metrics['cycle_rank']}  bridges {len(metrics['bridges'])}"
                  f"  lambda2 {metrics['normalized_laplacian_lambda2']:.4f}",
                  font=small_font, fill=TEXT)
        draw.text((x, baseline + 53),
                  f"{args.agents} agents / {crossing} cross-region trips / {args.corridor_width}-cell corridors",
                  font=small_font, fill=MUTED)
        print(f"{family}: connected {owner.shape[1]}x{owner.shape[0]} grid; "
              f"cycles={metrics['cycle_rank']}, bridges={len(metrics['bridges'])}, "
              f"lambda2={metrics['normalized_laplacian_lambda2']:.5f}")
    gallery.save(args.output / "gallery.png")
    print(f"Gallery: {args.output / 'gallery.png'}")
    print("All goals individually reachable; joint feasibility is NOT certified.")


if __name__ == "__main__":
    main()
