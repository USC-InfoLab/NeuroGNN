"""Data pipeline tests on a small synthetic corpus in the TUSZ v2.x layout"""
import glob
import os
import subprocess
import sys

import numpy as np
import pyedflib
import pytest

from constants import INCLUDED_CHANNELS
from data import data_utils
from data import generate_file_markers as gfm
from data.dataloader_detection import computeSliceMatrix

REPO = data_utils.REPO_ROOT
HEADER = ("# version = csv_v1.0.0\n# duration = 60.0000 secs\n#\n"
          "channel,start_time,stop_time,label,confidence\n")


def run(cwd, *args, **env):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, text=True,
                            capture_output=True, env={**os.environ, **env})
    assert result.returncode == 0, result.stderr
    return result.stdout


def write_recording(directory, name, freq=250, secs=60):
    os.makedirs(directory, exist_ok=True)
    base = os.path.join(directory, name)
    rng = np.random.default_rng(0)
    with pyedflib.EdfWriter(base + ".edf", len(INCLUDED_CHANNELS)) as f:
        f.setSignalHeaders([
            dict(label=ch + "-REF", dimension="uV", sample_frequency=freq,
                 physical_min=-500, physical_max=500, digital_min=-32768,
                 digital_max=32767, transducer="", prefilter="")
            for ch in INCLUDED_CHANNELS])
        f.writeSamples([rng.normal(0, 50, freq * secs) for _ in INCLUDED_CHANNELS])
    with open(base + ".csv_bi", "w") as f:
        f.write(HEADER + "TERM,0.0,15.0,bckg,1.0\nTERM,15.0,22.0,seiz,1.0\n"
                "TERM,22.0,60.0,bckg,1.0\n")
    with open(base + ".csv", "w") as f:
        f.write(HEADER + "FP1-F7,15.0,22.0,cpsz,1.0\nF7-T3,16.0,20.0,cpsz,1.0\n"
                "FP1-F7,22.0,60.0,bckg,1.0\n")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("tusz")
    for split, patients in (("train", "abcd"), ("eval", "ae")):
        for p in patients:
            write_recording(str(root / "edf" / split / p), "{}_s001_t00{}".format(
                p * 8, int(split == "eval")))
    # Run from an unrelated directory: nothing may depend on the cwd
    run(root, os.path.join(REPO, "data/resample_signals.py"),
        "--raw_edf_dir", root / "edf", "--save_dir", root / "new" / "resampled")
    run(root, os.path.join(REPO, "data/generate_file_markers.py"),
        "--raw_data_dir", root / "edf", "--resampled_dir", root / "new" / "resampled",
        "--output_dir", root / "markers", "--clip_lens", "12", "--dev_ratio", "0.25")
    return root


def read(corpus, task, fn):
    with open(corpus / "markers" / ("file_markers_" + task) / fn) as f:
        return [line.strip().split(",") for line in f]


def test_markers_have_disjoint_patients(corpus):
    patients = {s: {gfm.patient_id(r[0]) for r in read(corpus, "ssl", s + "Set_seq2seq_12s.txt")}
                for s in ("train", "dev", "test")}
    assert len(patients["train"]) == 3 and len(patients["dev"]) == 1
    assert patients["test"] == {"e" * 8}  # patient a is also in train


def test_marker_contents(corpus):
    # The seizure at 15-22s is in clip 1 (12-24s) only
    assert read(corpus, "detection", "testSet_seq2seq_12s_sz.txt") == [
        ["eeeeeeee_s001_t001.edf_1.h5", "1"]]
    assert len(read(corpus, "detection", "testSet_seq2seq_12s_nosz.txt")) == 4
    assert read(corpus, "classification", "testSet_seizure_files.txt") == [
        ["eeeeeeee_s001_t001.edf", "0", "0"]]
    assert read(corpus, "ssl", "testSet_seq2seq_12s.txt")[0] == [
        "eeeeeeee_s001_t001.edf_0.h5", "eeeeeeee_s001_t001.edf_1.h5"]


def test_clip_labels_match_dataloader(corpus):
    edf = str(corpus / "edf/eval/e/eeeeeeee_s001_t001.edf")
    h5 = str(corpus / "new/resampled/eeeeeeee_s001_t001.h5")
    labels = gfm.get_clip_labels(200 * 60, data_utils.getSeizureTimes(edf), 5)
    assert labels == [computeSliceMatrix(h5, edf, i, clip_len=5)[1] for i in range(12)]


@pytest.mark.parametrize("task", ["detection", "classification"])
def test_preprocess(corpus, task):
    out = corpus / "preproc" / task
    run(REPO, "./data/preprocess_{}.py".format(task), "--resampled_dir",
        corpus / "new" / "resampled", "--raw_data_dir", corpus / "edf",
        "--output_dir", out, "--clip_len", 12, "--is_fft",
        NEUROGNN_FILE_MARKERS_DIR=str(corpus / "markers"))
    assert len(glob.glob(str(out / "clipLen12_timeStepSize1/*.h5"))) == (
        25 if task == "detection" else 5)


@pytest.mark.parametrize("loader, function, kwargs", [
    ("detection", "load_dataset_detection", {"use_fft": True}),
    ("detection", "load_dataset_detection_sampled", {"use_fft": True, "train_sampling_ratio": 0.5}),
    ("classification", "load_dataset_classification", {"use_fft": True}),
    ("ssl", "load_dataset_ssl", {"use_fft": True, "input_len": 12}),
    ("densecnn_classification", "load_dataset_densecnn_classification", {"use_fft": True}),
    ("densecnn_classification", "load_dataset_densecnn_classification", {"use_fft": False}),
    ("densecnn_detection", "load_dataset_detection", {"use_fft": True}),
])
def test_dataloaders(corpus, monkeypatch, loader, function, kwargs):
    import importlib
    module = importlib.import_module("data.dataloader_" + loader)
    task = loader.split("_")[-1]
    monkeypatch.setattr(module, "FILEMARKER_DIR", str(corpus / "markers" / ("file_markers_" + task)))
    if loader != "ssl":
        kwargs = {"max_seq_len": 12, **kwargs}
    loaders, _, _ = getattr(module, function)(
        input_dir=str(corpus / "new/resampled"), raw_data_dir=str(corpus / "edf"),
        train_batch_size=2, test_batch_size=2, num_workers=0, **kwargs)
    for split in ("train", "dev", "test"):
        x = next(iter(loaders[split]))[0]
        assert np.isfinite(x.numpy()).all()


def test_seizure_times_v1(tmp_path):
    (tmp_path / "f.tse_bi").write_text(
        "version = tse_v1.0.0\n\n0.0000 5.0000 bckg 1.0000\n5.0000 9.5000 seiz 1.0000\n")
    assert data_utils.getSeizureTimes(str(tmp_path / "f.edf")) == [[5.0, 9.5]]


@pytest.mark.parametrize("split, count", [("train", 34717), ("dev", 4921), ("test", 7969)])
def test_shipped_ssl_markers_are_complete(split, count):
    with open(os.path.join(REPO, "data/file_markers_ssl", split + "Set_seq2seq_60s.txt")) as f:
        assert sum(1 for _ in f) == count
