"""Check that distributions contain imaging code and packaged measurements."""

import email
import hashlib
import json
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path


def test_distributions_include_imaging_without_deferred_modules(tmp_path: Path) -> None:
    """Ship imaging inputs and MCS support without spectroscopy or TTM code."""
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        ["uv", "build", "--out-dir", str(tmp_path)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(tmp_path.glob("*.whl"))
    assert wheel.name.endswith("-py3-none-any.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert not any(
            name.startswith(("brighteyes/spectroscopy/", "brighteyes/ttm/"))
            or name.endswith((".pyd", ".so"))
            for name in names
        )
        for source in (root / "src/brighteyes").rglob("*.py"):
            name = source.relative_to(root / "src").as_posix()
            assert archive.read(name) == source.read_bytes()
        catalog = json.loads(archive.read("brighteyes/datasets/_catalog.json"))
        for entry in catalog.values():
            if "path" in entry:
                data = archive.read("brighteyes/datasets/data/" + entry["path"])
                assert len(data) == entry["size"]
                assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as archive:
        names = [name.partition("/")[2] for name in archive.getnames()]
        assert not any(
            name.startswith(
                ("src/brighteyes/spectroscopy/", "src/brighteyes/ttm/", "rust/")
            )
            for name in names
        )
        assert "src/brighteyes/imaging/apr/_apr.py" in names
        assert "src/brighteyes/imaging/s2ism/_reconstruct.py" in names
        assert "src/brighteyes/imaging/focus_ism/_focus.py" in names
        assert "src/brighteyes/imaging/simulator/_image.py" in names
        assert "src/brighteyes/imaging/frc/_frc.py" in names
        assert "src/brighteyes/plotting/_images.py" in names
        assert "src/brighteyes/imaging/psf/_psf.py" in names
        assert "src/brighteyes/io/_reader.py" in names


def test_wheel_keeps_matplotlib_in_the_plot_extra(tmp_path: Path) -> None:
    """Require the computing packages always and matplotlib only for `plot`."""
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    with zipfile.ZipFile(next(tmp_path.glob("*.whl"))) as archive:
        name = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = email.message_from_bytes(archive.read(name))
    markers: dict[str, set[str]] = {}
    for line in metadata.get_all("Requires-Dist", []):
        requirement, _, marker = line.partition(";")
        name = re.split(r"[\s<>=!~\[]", requirement.strip(), maxsplit=1)[0]
        markers.setdefault(name.lower(), set()).add(
            marker.replace(" ", "").replace("'", '"')
        )
    assert metadata.get_all("Provides-Extra") == ["plot"]
    required = ("torch", "numpy", "scipy", "h5py", "pooch")
    assert {name for name, found in markers.items() if "" in found} == set(required)
    for name in required:
        assert markers[name] == {""}, name
    for name in ("matplotlib", "matplotlib-scalebar"):
        assert markers[name] == {'extra=="plot"'}, name
