#!/usr/bin/env python3
"""Exercise the shared weave stack schema and the geometry/voxel CLI path."""

import argparse
import json
import math
import subprocess
from pathlib import Path


NX, NY, NZ = 40, 30, 30
BOX = [1.0, 0.75, 0.6]
ROUND = {
    "type": "weave", "n_warp_yarns": 2, "n_weft_yarns": 4,
    "yarn_radius": 0.019, "amplitude": 0.046, "n_segments_per_yarn": 16,
}


def check(rvegen, work):
    work.mkdir(parents=True, exist_ok=True)
    source = work / "stack.json"

    schema = json.loads(subprocess.check_output([rvegen, "--schema"], text=True))["generator"]
    for kind in ("weave", "tow_weave"):
        fields = schema[kind]
        count_field = fields["n_layers"]
        assert count_field["type"] == "integer" and count_field["default"] == 1
        assert count_field["min"] == 1 and count_field["max"] == 4096
        assert count_field["sweepable"]
        spacing = fields["layer_spacing"]
        assert spacing["type"] == "double" and spacing["optional"]
        assert spacing["exclusive_min"] == 0 and spacing["sweepable"]
        for name in ("layer_angles", "layer_offsets_x", "layer_offsets_y"):
            field = fields[name]
            assert field["type"] == "list[double]" and field["optional"]
            assert not field["sweepable"]

    def run(generator, *, box=BOX, phases=False, error=None, check_only=False):
        config = {
            "domain_box": box, "generator": generator,
            "postprocess": [
                {"type": "geometry_model", "output_path": "model.json"},
                {"type": "voxel", "nx": NX, "ny": NY, "nz": NZ,
                 "min_voxels_per_feature": 0, "output_path": "grid.vox"},
            ],
        }
        if phases:
            config["phases"] = [{"name": "warp"}, {"name": "weft"}]
        source.write_text(json.dumps(config))
        command = [rvegen, "--quiet", "--output-dir", str(work), str(source)]
        if check_only:
            command.insert(1, "--check")
        result = subprocess.run(command, capture_output=True, text=True)
        output = result.stdout + result.stderr
        if error is not None:
            assert result.returncode != 0 and error in output, output
            return
        assert result.returncode == 0, output
        if check_only:
            return
        entities = json.loads((work / "model.json").read_text())["entities"]
        grid = [int(line) for line in (work / "grid.vox").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        return entities, grid

    assert run(ROUND) == run(ROUND | {
        "n_layers": 1, "layer_angles": [360], "layer_offsets_x": [1.0],
    })

    stack = ROUND | {"n_layers": 3, "layer_angles": [180, 90, 270]}
    unshifted, reference = run(stack)
    shifted = stack | {"layer_offsets_x": [0.125] * 3, "layer_offsets_y": [-0.125] * 3}
    entities, grid = run(shifted)
    assert (entities, grid) == run(shifted | {
        "layer_offsets_x": [1.125] * 3, "layer_offsets_y": [0.625] * 3,
    })

    count = ROUND["n_warp_yarns"] + ROUND["n_weft_yarns"]
    by_id = {entity["id"]: entity for entity in entities}
    assert len(by_id) == len(entities)
    assert any(entity["image_shift"] != [0, 0, 0] for entity in entities)
    assert {entity["group_id"] for entity in entities} == set(range(1, 3 * count + 1))
    assert set(grid) - {0} == set(range(1, 3 * count + 1))
    for entity in entities:
        primary = by_id[entity["group_id"]]
        index = (primary["id"] - 1) // count
        assert entity["metadata"] == primary["metadata"]
        assert primary["image_shift"] == [0, 0, 0]
        assert entity["image_shift"][2] == 0
        assert entity["metadata"]["layer_index"] == index
        assert entity["metadata"]["layer_angle"] == stack["layer_angles"][index]
        assert entity["metadata"]["layer_offset_x"] == 0.125
        assert entity["metadata"]["layer_offset_y"] == 0.625
        assert math.isclose(entity["metadata"]["layer_center_z"], 0.1 + 0.2 * index)
        for axis in range(3):
            assert math.isclose(
                entity["center"][axis],
                primary["center"][axis] + entity["image_shift"][axis] * BOX[axis],
                abs_tol=1e-12,
            )
        if primary["id"] == entity["id"]:
            vertices = entity["vertices"]
            width = max(v[0] for v in vertices) - min(v[0] for v in vertices)
            length = max(v[1] for v in vertices) - min(v[1] for v in vertices)
            is_warp = (entity["id"] - 1) % count < ROUND["n_warp_yarns"]
            runs_along_x = is_warp == (index == 0)
            assert (width > length) == runs_along_x

    # A shift by five voxels in X and minus five in Y must reproduce the
    # same geometry IDs with wraparound. Include every cell and both seams.
    for k in range(NZ):
        for j in range(NY):
            for i in range(NX):
                assert grid[(k * NY + j) * NX + i] == reference[
                    (k * NY + (j + 5) % NY) * NX + (i - 5) % NX]

    explicit, _ = run(stack | {"layer_spacing": 0.18})
    assert sorted({round(entity["metadata"]["layer_center_z"], 10)
                   for entity in explicit}) == [0.12, 0.3, 0.48]
    assert len(unshifted) > 3 * count
    for changes, error in [
        ({"n_layers": 0}, "n_layers"),
        ({"n_layers": 2.5}, "n_layers"),
        ({"n_layers": 4097}, "n_layers"),
        ({"layer_spacing": 0}, "layer_spacing"),
        ({"layer_spacing": -1}, "layer_spacing"),
        ({"layer_spacing": 0.1}, "ply height"),
        ({"layer_spacing": 0.24}, "periodic neighbour"),
        ({"layer_spacing": 0.4}, "outside the cell"),
        ({"layer_angles": [0, 45, 0]}, "multiples of 90"),
        ({"layer_angles": []}, "exactly n_layers"),
        ({"layer_offsets_y": [0, 0]}, "exactly n_layers"),
    ]:
        run(stack | changes, error=error)

    # Workbench calls --check before a run. Domain-dependent layer
    # errors must be reported there, without writing geometry or voxels.
    for changes, error in [
        ({"layer_spacing": 0.1}, "ply height"),
        ({"layer_spacing": 0.24}, "periodic neighbour"),
        ({"layer_angles": [0, 45, 0]}, "multiples of 90"),
    ]:
        run(stack | changes, error=error, check_only=True)
    (work / "model.json").unlink()
    (work / "grid.vox").unlink()
    run(shifted, check_only=True)
    assert not (work / "model.json").exists() and not (work / "grid.vox").exists()

    # Touching plies remain valid when global Z rounding is larger than
    # local crimp rounding. These centres are still readily discernible.
    run(ROUND | {"amplitude": 0.05, "yarn_radius": 0.025, "n_layers": 2,
                 "layer_spacing": 0.15000000000000002}, box=[*BOX[:2], 20.0])
    run(ROUND | {"amplitude": 0.08, "yarn_radius": 0.02, "n_layers": 2,
                 "layer_spacing": 0.2}, box=[*BOX[:2], 500.0])

    # The centres or the crimp can vanish in a box that is much taller
    # than the plies. Test both lost centres and insufficient resolution
    # with centres still distinct.
    tall = [*BOX[:2], 1e16]
    run(ROUND | {"n_layers": 2, "layer_spacing": 0.2},
        box=tall, error="Z resolution")
    run(ROUND | {"n_layers": 2, "layer_spacing": 100.0},
        box=tall, error="Z resolution")
    run(ROUND | {"layer_angles": [90]}, box=tall, error="Z resolution")

    # The legacy one-ply tow output keeps its existing fit behaviour.
    # A transformed ply checks the bounds of the fibres after mitring.
    tight_tow = ROUND | {
        "type": "tow_weave", "yarn_radius": 0.025, "amplitude": 0.08,
        "n_fibres_per_tow": 19, "fibre_radius_factor": 0.15,
    }
    run(tight_tow, box=[1.0, 1.0, 0.21])
    for check_only in [False, True]:
        run(tight_tow | {"layer_angles": [180]}, box=[1.0, 1.0, 0.21],
            error="layer geometry leaves the cell", check_only=check_only)

    flat2d = ROUND | {"amplitude": 0.0}
    run(flat2d | {"n_layers": 2}, box=BOX[:2], error="2D domain")
    run(flat2d | {"layer_spacing": 0.1}, box=BOX[:2], error="2D domain")

    budget = ROUND | {
        "type": "tow_weave", "n_layers": 4, "n_fibres_per_tow": 133,
        "fibre_radius_factor": 0.02, "n_segments_per_yarn": 4096,
    }
    run(budget, error="resource limit")
    run(budget | {"n_fibres_per_tow": 2**32}, error="n_fibres_per_tow")

    # Both yarn and tow adapters preserve phase assignments across rotated
    # plies, for circular and upright flat cross sections.
    flat = (ROUND | {"yarn_width": 0.1, "yarn_thickness": 0.036})
    del flat["yarn_radius"]
    for generator in [
        ROUND | {"type": "tow_weave", "n_fibres_per_tow": 7},
        flat,
        flat | {"type": "tow_weave", "fibre_radius": 0.009, "fibre_fraction": 0.2},
    ]:
        model, voxels = run(generator | {
            "n_layers": 2, "layer_angles": [0, 270],
            "layer_offsets_x": [0.0, 0.125],
            "warp_phase_name": "warp", "weft_phase_name": "weft",
        }, phases=True)
        for index in range(2):
            ply = [e for e in model if e["metadata"]["layer_index"] == index
                   and e["id"] == e["group_id"]]
            assert len(ply) >= count
            assert len(ply) % count == 0
            assert [e["phase_id"] for e in ply] == (
                [1] * (len(ply) // count * ROUND["n_warp_yarns"])
                + [2] * (len(ply) // count * ROUND["n_weft_yarns"])
            )
        assert set(voxels) == {0, 1, 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvegen", required=True)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    check(args.rvegen, args.work)
