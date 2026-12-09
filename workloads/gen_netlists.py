#!/usr/bin/env python3
"""Generate controlled synthetic VLSI netlists for DREAMPlace computeHPWL evaluation."""

import argparse
import json
import math
import os
import random


def make_coords(num_nodes: int, seed: int):
    rng = random.Random(seed)
    x = [round(rng.uniform(0.0, 1000.0), 3) for _ in range(num_nodes)]
    y = [round(rng.uniform(0.0, 1000.0), 3) for _ in range(num_nodes)]
    return x, y


def build_netlist(name: str, degrees: list[int], num_nodes: int, x: list[float],
                  y: list[float], sequential_pins: bool, seed: int):
    rng = random.Random(seed)
    netpin_start = [0]
    flat_netpin = []
    cur = 0
    for net_id, deg in enumerate(degrees):
        if sequential_pins:
            for k in range(deg):
                flat_netpin.append((cur + k) % num_nodes)
            cur += deg
        else:
            # Distinct pins within a net (sampled across placement cells) to mimic realistic indirect coordinates
            if deg <= num_nodes:
                pins = rng.sample(range(num_nodes), deg)
            else:
                pins = [rng.randrange(num_nodes) for _ in range(deg)]
            flat_netpin.extend(pins)
        netpin_start.append(len(flat_netpin))

    net_mask = [1] * len(degrees)
    return {
        "name": name,
        "num_nets": len(degrees),
        "num_nodes": num_nodes,
        "num_pins": len(flat_netpin),
        "degrees": degrees,
        "netpin_start": netpin_start,
        "flat_netpin": flat_netpin,
        "net_mask": net_mask,
        "x": x,
        "y": y,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/home/antigravity/eda_hpwl_project/workloads/netlists")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Micro-validation A: Uniform 1-warp (32 nets x degree 2 = 64 pins, sequential node IDs)
    x_u, y_u = make_coords(128, seed=101)
    micro_uniform = build_netlist(
        "micro_uniform",
        degrees=[2] * 32,
        num_nodes=128,
        x=x_u,
        y=y_u,
        sequential_pins=True,
        seed=101,
    )

    # 2. Micro-validation B: Skewed 1-warp (31 nets x deg 2 + net 31 x deg 18 = 80 pins)
    x_ms, y_ms = make_coords(128, seed=102)
    micro_skewed = build_netlist(
        "micro_skewed",
        degrees=[2] * 31 + [18],
        num_nodes=128,
        x=x_ms,
        y=y_ms,
        sequential_pins=True,
        seed=102,
    )

    # 3. Balanced 512 nets (16 warps, exact 2048 total pins, 1024 nodes)
    # 512 nets x avg degree 4 = 2048 pins: mix of {3, 4, 5} with exact mean 4.0
    rng_b = random.Random(2026)
    bal_degrees = [3] * 128 + [4] * 256 + [5] * 128
    rng_b.shuffle(bal_degrees)
    assert len(bal_degrees) == 512 and sum(bal_degrees) == 2048
    x_512, y_512 = make_coords(1024, seed=303)
    balanced_512 = build_netlist(
        "balanced_512",
        degrees=bal_degrees,
        num_nodes=1024,
        x=x_512,
        y=y_512,
        sequential_pins=False,
        seed=304,
    )

    # 4. Skewed 512 nets (16 warps, EXACT same 2048 total pins & 1024 nodes & coordinates!)
    # Heavy-tailed VLSI distribution:
    #   416 low-degree nets (deg 2: 240 nets -> 480 pins; deg 3: 176 nets -> 528 pins) = 1008 pins
    #    80 medium nets (deg 4..10: 48*4=192, 16*6=96, 16*8=128 -> 416 pins)
    #    16 high-fanout nets (4*16=64, 4*24=96, 4*48=192, 4*68=272 -> 624 pins)
    # Total nets = 416 + 80 + 16 = 512; Total pins = 1008 + 416 + 624 = 2048
    rng_s = random.Random(404)
    skew_degrees = (
        [2] * 240
        + [3] * 176
        + [4] * 48
        + [6] * 16
        + [8] * 16
        + [16] * 4
        + [24] * 4
        + [48] * 4
        + [68] * 4
    )
    assert len(skew_degrees) == 512 and sum(skew_degrees) == 2048
    rng_s.shuffle(skew_degrees)
    skewed_512 = build_netlist(
        "skewed_512",
        degrees=skew_degrees,
        num_nodes=1024,
        x=x_512,
        y=y_512,
        sequential_pins=False,
        seed=305,
    )

    for nl in [micro_uniform, micro_skewed, balanced_512, skewed_512]:
        path = os.path.join(args.out_dir, f"{nl['name']}.json")
        with open(path, "w") as f:
            json.dump(nl, f)
        degs = nl["degrees"]
        print(
            f"Wrote {path}: nets={nl['num_nets']}, pins={nl['num_pins']}, "
            f"nodes={nl['num_nodes']}, min_deg={min(degs)}, max_deg={max(degs)}, "
            f"mean_deg={sum(degs)/len(degs):.2f}"
        )


if __name__ == "__main__":
    main()
