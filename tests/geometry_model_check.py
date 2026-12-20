#!/usr/bin/env python3
"""Check stable geometry groups and phase IDs against a real periodic voxel run."""

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvegen", required=True)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.examples / "periodic_spheres_gmsh_3d.json").read_text())
    config["phases"] = [{"name": "matrix"}, {"name": "particle"}]
    config["phase_assignment"] = {"matrix": "matrix", "by_shape_type": {"sphere": "particle"}}
    config["postprocess"] = [
        {"type": "geometry_model", "output_path": "model.json"},
        {"type": "voxel", "nx": 16, "ny": 16, "nz": 16, "output_path": "grid.vox"},
    ]
    source = args.work / "input.json"
    source.write_text(json.dumps(config))
    subprocess.run([args.rvegen, "--quiet", "--output-dir", str(args.work), str(source)],
                   check=True, capture_output=True, text=True)
    model = json.loads((args.work / "model.json").read_text())
    assert model["format"] == "rvegen-geometry-model" and model["version"] == 1
    assert model["id_scheme"] == "phase" and model["matrix_phase_id"] == 1
    assert model["phases"] == [{"id": 1, "name": "matrix"}, {"id": 2, "name": "particle"}]
    entities = model["entities"]
    by_id = {entity["id"]: entity for entity in entities}
    assert len(by_id) == len(entities) and any(e["group_id"] != e["id"] for e in entities)
    for entity in entities:
        assert entity["phase_id"] == 2
        primary = by_id[entity["group_id"]]
        assert primary["group_id"] == primary["id"]
        assert primary["image_shift"] == [0, 0, 0]
        if entity["group_id"] != entity["id"]:
            assert entity["image_shift"] != [0, 0, 0]
    header = (args.work / "grid.vox").read_text().splitlines()[:12]
    assert "# phase 1 = matrix" in header and "# phase 2 = particle" in header
    print(f"geometry_model_check: {len(entities)} entities, {len({e['group_id'] for e in entities})} groups OK")


if __name__ == "__main__":
    main()
