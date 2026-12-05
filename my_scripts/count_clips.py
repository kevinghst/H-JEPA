
import argparse

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass


def get_episode_lengths(f, key):
    data = f[key][:]
  
    if key in ("ep_idx", "episode_idx"):
        _, counts = np.unique(data, return_counts=True)
        return counts
    return data


def level1_frames_needed(num_steps, strides, windows):
    """strides/windows are listed for levels 2, 3, ... in order."""
    need = num_steps
    for stride, window in zip(reversed(strides), reversed(windows)):
        need = (need - 1) * stride + window
    return need


def count_clips(lengths, raw_len):
    return int(np.clip(lengths - raw_len + 1, 0, None).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("h5_path")
    parser.add_argument("--len-key", default="ep_len")
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--strides", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--windows", type=int, nargs="+", default=None)
    parser.add_argument("--num-steps", type=int, default=4)
    args = parser.parse_args()

    windows = args.windows or [1] * len(args.strides)
    if len(windows) != len(args.strides):
        raise SystemExit("--windows needs one value per entry in --strides")

    with h5py.File(args.h5_path, "r") as f:
        lengths = get_episode_lengths(f, args.len_key)

    print(f"episodes: {len(lengths)}")
    print(f"length min/mean/max: {lengths.min()} / {lengths.mean():.1f} / {lengths.max()}")
    print()

    flat = None
    for k in range(1, len(args.strides) + 2):
        need1 = level1_frames_needed(args.num_steps, args.strides[:k - 1], windows[:k - 1])
        raw_len = (need1 - 1) * args.frameskip + 1
        n = count_clips(lengths, raw_len)
        if flat is None:
            flat = n
        ratio = n / flat if flat else float("nan")
        print(f"{k} level(s): level-1 frames={need1:3d}  raw steps={raw_len:4d}  "
              f"clips={n:9d}  ratio vs flat={ratio:.2f}")


if __name__ == "__main__":
    main()