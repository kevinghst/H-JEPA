
import sys

import h5py


try:
    import hdf5plugin  
except ImportError:
    print("reading image columns may fail")


def show(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"{name:40s} shape={str(obj.shape):25s} dtype={obj.dtype}")


if len(sys.argv) != 2:
    print("python inspect_h5.py path/to/file.h5")
    sys.exit(1)

with h5py.File(sys.argv[1], "r") as f:
    f.visititems(show)