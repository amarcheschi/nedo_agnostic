"""Build a Blender extension ZIP without requiring Blender or solver packages."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build():
    source = Path(__file__).resolve().parent / "nedo_physics"
    target = source.parents[1] / "dist" / "nedo_physics.zip"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for file in [
            source / "blender_manifest.toml",
            source / "LICENSE",
            *sorted(source.glob("*.py")),
        ]:
            archive.write(file, file.name)
    print(target)


if __name__ == "__main__":
    build()
