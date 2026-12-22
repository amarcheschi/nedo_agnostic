"""Opt-in import of the external example data linked by zhojyu/nedo@7fdfb8c."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

URL = (
    "https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk"
    "?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=1"
)
ARCHIVE = "nedo-examples.zip"
LIMIT = 400_000_000
PRESETS = Path(__file__).with_name("presets")
DIGESTS = {
    "kick": {
        "body.npz": "9b3c92d67833a3324faca80bc44f11fc3f5390cfbfd8fdbfdfc402e59bd19c2c",
        "garment.npz": "2b7dff32894e45e54d465e12fd8b6922d655ee33b877fe4b142470fa39e13fb9",
    },
    "ballet": {
        "body.npz": "85cb16490a6677d7341e264eeee35d931c367fbb22116a4f64c9aa90310fb416",
        "garment.npz": "a60c023a8e9d98f0f4205fc4d6d579e6006287758df7defc05d2fd8eb36f7328",
    },
    "jump": {
        "body.npz": "d7cd5b1f54bd8c09364c2a0d0b636f92c905e65a38785670bcd9e530b0591d06",
        "garment.npz": "2dab9b57315f18f1cb370ec6e82c451da6fb7b14203150548dbb894dae8202ec",
    },
    "rumba": {
        "body.npz": "5429f37880efa8dbdf66c2ddf6b51a1eac4850c104d416e6c0c2aa864c0b3e0e",
        "garment.npz": "cf7a5508d21d7638ac2d114b87048f09886b505f3504a7681233573f3f322a2d",
    },
    "two-layers": {
        "body.npz": "7d284b373f863434647eee6f8ec833e4fc57ef18a90a08714efab79a208372cf",
        "garment.npz": "3639d915e4cf8151824861cb35c64115df00b0397e658979e59e21ee2a1edbf0",
    },
}


def _copy(stream, path, limit):
    digest = hashlib.sha256()
    with path.open("wb") as output:
        while chunk := stream.read(1024 * 1024):
            limit -= len(chunk)
            if limit < 0:
                raise ValueError("Example download exceeds size limit")
            output.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def _extract(archive, stage, name):
    # Dropbox's folder download wraps the original ZIP in a second archive.
    with ZipFile(archive) as outer:
        if ARCHIVE in outer.namelist():
            with outer.open(ARCHIVE) as stream:
                archive = stage / ARCHIVE
                _copy(stream, archive, LIMIT)
    with ZipFile(archive) as data:
        for filename, expected in DIGESTS[name].items():
            with data.open(f"nedo-examples/{name}/{filename}") as stream:
                if _copy(stream, stage / filename, 100_000_000) != expected:
                    raise ValueError(f"Unexpected SHA-256 for {name}/{filename}")
    return archive


def prepare_example(name, root, download=False):
    directory = root / name
    if all((directory / f).is_file() for f in DIGESTS[name]):
        return directory
    if directory.exists():
        raise ValueError(
            f"Incomplete example at {directory}; choose another --examples-dir"
        )
    archive = root / ARCHIVE
    if not archive.exists() and not download:
        raise ValueError(
            f"Missing {directory}; use --download or place the official ZIP at {archive}"
        )
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as work:
        stage = Path(work)
        source = archive
        if not source.exists():
            print("Downloading NeDO examples from Dropbox (~309 MB)...", flush=True)
            source = stage / "download.zip"
            with urlopen(URL, timeout=120) as stream:
                _copy(stream, source, LIMIT)
        ready = stage / name
        ready.mkdir()
        try:
            inner = _extract(source, ready, name)
        except (BadZipFile, KeyError) as exc:
            raise ValueError("Expected the official NeDO examples ZIP") from exc
        if source != archive:
            inner.replace(archive)
        elif inner != archive:
            inner.unlink()
        ready.rename(directory)
    return directory
