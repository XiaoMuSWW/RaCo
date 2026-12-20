import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import eth3d_sample_local as ev

SCENES = {
    "pipes": 14,
    "meadow": 15,
    "terrace": 23,
    "office": 26,
    "kicker": 31,
    "relief": 31,
    "relief_2": 31,
    "courtyard": 38,
    "playground": 38,
    "terrains": 42,
    "delivery_area": 44,
    "electro": 45,
    "facade": 76,
}


def check_dataset(root, expected_views):
    calibration = root / "dslr_calibration_jpg"

    if not calibration.is_dir():
        raise FileNotFoundError(calibration)

    scene = ev.pycolmap.Reconstruction(calibration)

    if len(scene.images) != expected_views:
        raise ValueError(
            f"Expected {expected_views} views, "
            f"found {len(scene.images)}"
        )

    for im in scene.images.values():
        cam = scene.cameras[im.camera_id]

        image_path = root / "images" / im.name
        depth_path = root / "ground_truth_depth" / im.name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not depth_path.is_file():
            raise FileNotFoundError(depth_path)

        expected_bytes = cam.height * cam.width * 4
        actual_bytes = depth_path.stat().st_size

        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Invalid depth file: {depth_path}\n"
                f"Expected: {expected_bytes} bytes\n"
                f"Actual: {actual_bytes} bytes"
            )

    scan_root = root / "dslr_scan_eval"
    alignment = scan_root / "scan_alignment.mlp"

    if not alignment.is_file():
        raise FileNotFoundError(alignment)

    meshes = list(ET.parse(alignment).iter("MLMesh"))

    if not meshes:
        raise ValueError("No laser scan files found")

    for mesh in meshes:
        path = scan_root / mesh.get("filename")

        if not path.is_file():
            raise FileNotFoundError(path)

    print(f"Dataset verified: {root.name}", flush=True)
    print(f"Views: {len(scene.images)}", flush=True)
    print(f"Laser scans: {len(meshes)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=SCENES)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    ev.ROOT = Path("data/eth3d") / args.scene
    ev.OUT = Path("results/my_eth3d_all") / args.scene
    ev.CACHE = ev.ROOT / "raco_near8_multi.npz"

    print(f"Scene: {args.scene}", flush=True)
    print(f"Dataset: {ev.ROOT}", flush=True)
    print(f"Output: {ev.OUT}", flush=True)

    check_dataset(ev.ROOT, SCENES[args.scene])

    if args.check_only:
        return

    ev.OUT.mkdir(parents=True, exist_ok=True)

    ev.torch.backends.cudnn.benchmark = False

    ev.main()


if __name__ == "__main__":
    main()
