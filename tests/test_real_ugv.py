import runpy
import sys
from pathlib import Path
from shutil import copytree
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from examples.make_demo import make_demo


def test_offline_talbot_extraction(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "examples/fetch_ugv_windows.py"
    monkeypatch.chdir(tmp_path)
    make_demo(Path("demo.bag"))
    name = "Robot_Dataset/Talbot_UGV/magpie2Dataset_57.bag"
    with ZipFile("robot.zip", "w", ZIP_DEFLATED) as archive:
        archive.write("demo.bag", name)
        info = archive.getinfo(name)
    monkeypatch.setattr(sys, "argv", [str(script), "--archive", "robot.zip", "57:2", "57:0"])
    runpy.run_path(str(script))
    full = Path("data/full/talbot_57.bag")
    prefix = Path("data/survey/talbot_57.bag")
    assert full.stat().st_size > prefix.stat().st_size > 0
    assert not prefix.with_suffix(".crc").exists()
    assert full.with_suffix(".crc").read_text().split() == [
        f"{info.CRC:08x}", str(info.compress_size), str(info.file_size)
    ]

def test_full_run_never_falls_back_to_survey(tmp_path, monkeypatch):
    pytest.importorskip("gtsam")
    project = Path(__file__).resolve().parents[1]
    copytree(project / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_real_ugv.py", "--full"])
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    script = runpy.run_path(str(project / "examples/check_real_ugv.py"))
    survey = Path("data/survey/talbot_57.bag")
    survey.parent.mkdir(parents=True)
    survey.touch()
    with pytest.raises(ValueError, match="CRC"):
        script["run"](57, k=47)
    full = Path("data/full/talbot_57.bag")
    full.parent.mkdir()
    full.touch()
    with pytest.raises(ValueError, match="CRC"):
        script["full_source"](57)
    full.with_suffix(".crc").write_text("12345678 123 456\n")
    assert script["full_source"](57) == full
    with pytest.raises(ValueError, match="held-out"):
        script["run"](47, k=47)
