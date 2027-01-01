"""Ridge probe on the frozen level-1 pixel encoder: read agent xy and block xy from single frames,
with white frames and with pasted backgrounds. usage: python probe.py CKPT TRAIN_H5 BANKS_DIR"""
import sys, torch, numpy as np, h5py, hdf5plugin
import os; R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, os.path.join(R, 'h_jepa')); sys.path.insert(0, R)
ck = sys.argv[1]; m = torch.load(ck, map_location='cpu', weights_only=False).cuda().eval()
enc = m.jepas[0].encoder; pix = getattr(enc, 'pixel_encoder', enc); print(type(enc).__name__, type(pix).__name__, flush=True)
h = h5py.File(sys.argv[2], 'r'); rng = np.random.default_rng(0)
rows = np.sort(rng.choice(len(h['state']), 3000, replace=False)); X = torch.from_numpy(h['pixels'][rows]).permute(0, 3, 1, 2); Y = torch.from_numpy(h['state'][rows][:, :4]).float().cuda()
bgtr, bgte = (torch.load(f'{sys.argv[3]}/bg_bank_{s}.pt') for s in ('train', 'test'))
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
put = lambda x, b: x if b is None else torch.where((x >= 245).all(1, keepdim=True), b, x)
@torch.no_grad()
def E(x): return torch.cat([pix(((x[i:i + 200].float().cuda() / 255) - MEAN) / STD).float().reshape(len(x[i:i + 200]), -1) for i in range(0, len(x), 200)])
def wb(idx, bank, s): g = torch.Generator().manual_seed(s); return E(put(X[idx], bank[torch.randint(0, len(bank), (len(idx),), generator=g)]))
tr, te = np.arange(2000), np.arange(2000, 3000)
def r2(Zt, Yt, Ze, Ye):
    A = torch.cat([Zt, torch.ones(len(Zt), 1, device='cuda')], 1); W = torch.linalg.solve(A.T @ A + torch.eye(A.shape[1], device='cuda'), A.T @ Yt)
    P = torch.cat([Ze, torch.ones(len(Ze), 1, device='cuda')], 1) @ W; r = 1 - ((P - Ye) ** 2).sum(0) / ((Ye - Ye.mean(0)) ** 2).sum(0); return round(r[:2].mean().item(), 3), round(r[2:].mean().item(), 3)
zw_tr, zw_te = E(X[tr]), E(X[te]); zb_tr, zb_te = wb(tr, bgtr, 1), wb(te, bgte, 2)
print('dim', zw_tr.shape[1], '| R2 (agent, block): white->white', r2(zw_tr, Y[tr], zw_te, Y[te]), 'white->test-bg', r2(zw_tr, Y[tr], zb_te, Y[te]), 'train-bg->test-bg', r2(zb_tr, Y[tr], zb_te, Y[te]), '| shift', round(float((E(X[te]) - zb_te).norm(dim=1).mean()), 2), 'between-frame', round(float((zw_te[:500] - zw_te[500:]).norm(dim=1).mean()), 2), flush=True)
