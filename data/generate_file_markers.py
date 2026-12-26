"""
Create the file markers (train/dev/test clip lists) and the FFT mean/std files
for any TUSZ release, including v2.x where files were renamed and the
annotations are stored in .csv/.csv_bi instead of .tse/.tse_bi files.

Run data/resample_signals.py first. The output directory has the same layout as
the markers shipped in data/. To use it, set the environment variable
NEUROGNN_FILE_MARKERS_DIR=<output-dir> for preprocessing and training.
"""
import argparse
import os
import pickle
import random
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h5py
import numpy as np
from tqdm import tqdm

from constants import FREQUENCY
from data import dataloader_classification, dataloader_detection
from data.data_utils import getSeizureTimes, readCsvAnnotations

# See data/file_markers_classification/README.md
SEIZURE_CLASSES = {
    "fnsz": 0, "spsz": 0, "cpsz": 0,  # combined focal
    "gnsz": 1,                        # generalized non-specific
    "absz": 2,                        # absence
    "tnsz": 3, "tcsz": 3,             # combined tonic
}


def find_edf_files(directory):
    """
    Returns:
        dict, key is the edf file name, value is its full path
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(directory)
    edf_files = {}
    for path, _, files in os.walk(directory):
        for name in files:
            if name.endswith(".edf"):
                if name in edf_files:
                    raise ValueError("Duplicate edf file name: " + name)
                edf_files[name] = os.path.join(path, name)
    return edf_files


def patient_id(edf_name):
    return edf_name.split("_")[0]


def split_by_patient(edf_files, dev_ratio, seed):
    """Split files into train and dev sets with disjoint patients"""
    patients = sorted({patient_id(name) for name in edf_files})
    if len(patients) < 2:
        raise ValueError("Need at least 2 training patients to create a dev set.")
    random.Random(seed).shuffle(patients)
    num_dev = min(max(1, round(dev_ratio * len(patients))), len(patients) - 1)
    dev_patients = set(patients[:num_dev])
    train = {k: v for k, v in edf_files.items() if patient_id(k) not in dev_patients}
    dev = {k: v for k, v in edf_files.items() if patient_id(k) in dev_patients}
    return train, dev


def drop_patients(edf_files, other_files):
    """Remove the files of patients who also appear in other_files"""
    patients = {patient_id(name) for name in other_files}
    return {k: v for k, v in edf_files.items() if patient_id(k) not in patients}


def get_typed_events(edf_path):
    """
    Returns:
        list of (start, stop, label) from the .tse (v1.x) or .csv (v2.x) file.
        The latter has one row per channel.
    """
    base_name = edf_path[: -len(".edf")]
    if os.path.exists(base_name + ".tse"):
        events = []
        with open(base_name + ".tse") as f:
            for line in f:
                fields = line.split()
                if len(fields) >= 3 and not line.startswith(("version", "#")):
                    events.append((float(fields[0]), float(fields[1]), fields[2]))
        return events
    return readCsvAnnotations(base_name + ".csv")


def get_seizure_class(seizure_time, events):
    """
    Class of the seizure type that overlaps most with the seizure, summed over
    channels. None if that type is not one of the classes used in the paper.
    """
    overlaps = {}
    for start, stop, label in events:
        overlap = min(stop, seizure_time[1]) - max(start, seizure_time[0])
        if label != "bckg" and overlap > 0:
            overlaps[label] = overlaps.get(label, 0) + overlap
    if not overlaps:
        return None
    return SEIZURE_CLASSES.get(max(overlaps, key=overlaps.get))


def get_clip_labels(num_samples, seizure_times, clip_len):
    """
    Binary seizure label of every full clip in a recording, using the same
    criterion as computeSliceMatrix in dataloader_detection.py
    """
    clip_size = FREQUENCY * clip_len
    labels = []
    for idx in range(num_samples // clip_size):
        start = idx * clip_size
        end = start + clip_size
        labels.append(int(any(
            end >= int(t[0] * FREQUENCY) and start <= int(t[1] * FREQUENCY)
            for t in seizure_times)))
    return labels


def has_enough_signal(seizure_times, idx, num_samples):
    """At least one second is left after the trimming in dataloader_classification.py"""
    previous_end = int(FREQUENCY * seizure_times[idx - 1][1]) if idx > 0 else 0
    start = max(previous_end + 1, int(FREQUENCY * (seizure_times[idx][0] - 2)))
    end = min(num_samples, int(FREQUENCY * seizure_times[idx][1]))
    return end - start >= FREQUENCY


def fft_mean_std(clips):
    """Scalar mean and std over an iterable of clips"""
    count, total, total_sq = 0, 0.0, 0.0
    for clip in clips:
        count += clip.size
        total += clip.sum(dtype=np.float64)
        total_sq += np.square(clip, dtype=np.float64).sum()
    mean = total / count
    return np.float64(mean), np.float64(np.sqrt(total_sq / count - mean ** 2))


def write_lines(path, rows):
    with open(path, "w") as f:
        f.writelines(",".join(map(str, row)) + "\n" for row in rows)


def write_stats(directory, suffix, clips, name):
    mean, std = fft_mean_std(tqdm(clips, desc="mean/std " + name))
    for prefix, value in (("means", mean), ("stds", std)):
        with open(os.path.join(directory, prefix + suffix), "wb") as f:
            pickle.dump(value, f)


def generate(splits, resampled_dir, output_dir, clip_lens=(12, 60), seed=123,
             max_stats_clips=5000):
    """
    Args:
        splits: dict, key is 'train', 'dev' or 'test', value is a dict of
            edf file name to full path
        resampled_dir: directory with the output of resample_signals.py
        output_dir: directory where the file_markers_* directories are created
        clip_lens: clip lengths in seconds
        seed: random seed for shuffling and for the clips used for mean/std
        max_stats_clips: maximum number of training clips used for mean/std
    """
    dirs = {}
    for task in ("detection", "classification", "ssl"):
        dirs[task] = os.path.join(output_dir, "file_markers_" + task)
        os.makedirs(dirs[task], exist_ok=True)
        if any(f.endswith((".txt", ".pkl")) for f in os.listdir(dirs[task])):
            raise FileExistsError("File markers already exist in " + dirs[task])

    rng = random.Random(seed)
    train = {}
    for split, edf_files in splits.items():
        clips = {c: {0: [], 1: []} for c in clip_lens}
        pairs = {c: [] for c in clip_lens}
        seizures = []
        num_skipped = 0
        for name, edf_path in tqdm(sorted(edf_files.items()), desc=split):
            h5_path = os.path.join(resampled_dir, name[: -len(".edf")] + ".h5")
            if not os.path.exists(h5_path):  # could not be resampled
                num_skipped += 1
                continue
            with h5py.File(h5_path, "r") as f:
                num_samples = f["resampled_signal"].shape[1]
            seizure_times = getSeizureTimes(edf_path)

            for c in clip_lens:
                labels = get_clip_labels(num_samples, seizure_times, c)
                fns = ["{}_{}.h5".format(name, i) for i in range(len(labels))]
                for fn, label in zip(fns, labels):
                    clips[c][label].append((fn, label))
                pairs[c].extend(zip(fns, fns[1:]))

            if seizure_times:
                events = get_typed_events(edf_path)
                for idx, t in enumerate(seizure_times):
                    seizure_class = get_seizure_class(t, events)
                    if seizure_class is not None and has_enough_signal(
                            seizure_times, idx, num_samples):
                        seizures.append((name, seizure_class, idx))

        print("{}: {} files ({} skipped, not in resampled_dir), {} seizures".format(
            split, len(edf_files) - num_skipped, num_skipped, len(seizures)))
        rng.shuffle(seizures)
        write_lines(os.path.join(
            dirs["classification"], split + "Set_seizure_files.txt"), seizures)
        for c in clip_lens:
            for label, suffix in ((1, "sz"), (0, "nosz")):
                rng.shuffle(clips[c][label])
                write_lines(os.path.join(dirs["detection"], "{}Set_seq2seq_{}s_{}.txt".format(
                    split, c, suffix)), clips[c][label])
            write_lines(os.path.join(
                dirs["ssl"], "{}Set_seq2seq_{}s.txt".format(split, c)), pairs[c])
        if split == "train":
            train = {"clips": clips, "pairs": pairs, "seizures": seizures}

    def h5_path(name):
        return os.path.join(resampled_dir, name[: -len(".edf")] + ".h5")

    def load_clips(clip_fns, clip_len):
        for fn in clip_fns:
            name, idx = fn[: -len(".h5")].rsplit("_", 1)
            yield dataloader_detection.computeSliceMatrix(
                h5_path(name), splits["train"][name], int(idx),
                clip_len=clip_len, is_fft=True)[0]

    def load_seizures(rows, clip_len):
        for name, _, idx in rows:
            yield dataloader_classification.computeSliceMatrix(
                h5_path(name), splits["train"][name], idx,
                clip_len=clip_len, is_fft=True)

    def sample(rows):
        return rng.sample(rows, min(len(rows), max_stats_clips))

    for c in clip_lens:
        # same class balance as during training
        seizure_clips, other_clips = train["clips"][c][1], train["clips"][c][0]
        balanced = seizure_clips + other_clips[: len(seizure_clips)]
        inputs = [
            ("detection", "_seq2seq_fft_{}s_szdetect_single.pkl",
             [fn for fn, _ in balanced], load_clips),
            ("ssl", "_seq2seq_fft_{}s_single.pkl",
             [fn for fn, _ in train["pairs"][c]], load_clips),
            ("classification", "_fft_{}s_single.pkl",
             train["seizures"], load_seizures),
        ]
        for task, suffix, rows, load in inputs:
            if not rows:
                print("WARNING: no {}s training clips for {}, mean/std not "
                      "written.".format(c, task))
                continue
            write_stats(dirs[task], suffix.format(c), load(sample(rows), c),
                        "{} {}s".format(task, c))


def main(args):
    def files(split_dir):
        return find_edf_files(os.path.join(args.raw_data_dir, split_dir))

    train = files(args.train_split)
    if args.dev_split is None:
        train, dev = split_by_patient(train, args.dev_ratio, args.seed)
    else:
        dev = drop_patients(files(args.dev_split), train)
    test = drop_patients(files(args.test_split), {**train, **dev})
    generate({"train": train, "dev": dev, "test": test}, args.resampled_dir,
             args.output_dir, args.clip_lens, args.seed, args.max_stats_clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_data_dir", required=True,
                        help="Directory that contains the split subdirectories, e.g. <tusz>/edf.")
    parser.add_argument("--resampled_dir", required=True,
                        help="Directory to resampled signals.")
    parser.add_argument("--output_dir", required=True,
                        help="Directory where the file_markers_* directories are created.")
    parser.add_argument("--train_split", default="train",
                        help="Name of the training subdirectory.")
    parser.add_argument("--dev_split", default=None,
                        help="Name of the validation subdirectory. If omitted, "
                             "validation patients are taken from the training set.")
    parser.add_argument("--test_split", default="eval",
                        help="Name of the test subdirectory.")
    parser.add_argument("--dev_ratio", type=float, default=0.1,
                        help="Ratio of training patients used for validation "
                             "if --dev_split is omitted.")
    parser.add_argument("--clip_lens", type=int, nargs="+", default=[12, 60],
                        help="EEG clip lengths in seconds.")
    parser.add_argument("--max_stats_clips", type=int, default=5000,
                        help="Maximum number of training clips used for mean/std.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed.")
    main(parser.parse_args())
