"""Build a Blender extension ZIP without requiring Blender or solver packages."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build(wheels_dir: Path | None = None, output: Path | None = None):
    source = Path(__file__).resolve().parent / "nedo_physics"
    target = output or (source.parents[1] / "dist" / "nedo_physics.zip")
    target.parent.mkdir(parents=True, exist_ok=True)

    wheel_files = sorted(wheels_dir.glob("*.whl")) if wheels_dir else []
    manifest_text = (source / "blender_manifest.toml").read_text(encoding="utf8")
    if wheel_files:
        wheel_lines = ",\n".join(f'  "./wheels/{w.name}"' for w in wheel_files)
        wheels_entry = f"wheels = [\n{wheel_lines},\n]\n"
        # TOML tables (e.g. [permissions]) apply to every following key, so
        # insert `wheels` before the first table header to keep it top-level.
        lines = manifest_text.splitlines(keepends=True)
        insert_at = next(
            (i for i, line in enumerate(lines) if line.lstrip().startswith("[")),
            len(lines),
        )
        lines.insert(insert_at, "\n" + wheels_entry)
        manifest_text = "".join(lines)

    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("blender_manifest.toml", manifest_text)
        archive.write(source / "LICENSE", "LICENSE")
        for file in sorted(source.glob("*.py")):
            archive.write(file, file.name)
        for wheel in wheel_files:
            archive.write(wheel, f"wheels/{wheel.name}")
    print(f"{target} ({len(wheel_files)} wheels bundled)")


def main():
    parser = argparse.ArgumentParser(description="Package the NeDO Physics Blender extension")
    parser.add_argument(
        "--wheels-dir",
        type=Path,
        default=None,
        help="Optional directory of .whl files to bundle inside the extension",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output ZIP path (default: dist/nedo_physics.zip)",
    )
    args = parser.parse_args()
    build(wheels_dir=args.wheels_dir, output=args.output)


if __name__ == "__main__":
    main()
