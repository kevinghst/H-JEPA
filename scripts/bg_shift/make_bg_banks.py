"""Build the two background banks from CIFAR-10 (public).

train bank: 2000 images of the CIFAR-10 *train* split (random subset, seed 0)
test bank : first 500 images of the CIFAR-10 *test* split
The two splits do not overlap, so test backgrounds are never seen in training.
Images are resized to 224x224 (bicubic) and stored as (N,3,224,224) uint8.

usage: python make_bg_banks.py OUT_DIR [CIFAR_ROOT]
"""
import sys, torch, torchvision, torchvision.transforms.functional as TF

out = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else f"{out}/cifar"
resize = lambda im: TF.pil_to_tensor(TF.resize(im, [224, 224], interpolation=TF.InterpolationMode.BICUBIC))

tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
idx = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:2000]
torch.save(torch.stack([resize(tr[int(i)][0]) for i in idx]), f"{out}/bg_bank_train.pt")

te = torchvision.datasets.CIFAR10(root, train=False, download=True)
torch.save(torch.stack([resize(te[i][0]) for i in range(500)]), f"{out}/bg_bank_test.pt")
print("saved", f"{out}/bg_bank_train.pt", f"{out}/bg_bank_test.pt")
