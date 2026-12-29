# Buoc 6: train mang tim ban chan. Nhan nam trong data/nhan.json
import json
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cau_hinh import *
from mang_chan import *

SO_VONG = int(sys.argv[1]) if len(sys.argv) > 1 else 50
FILE_RA = sys.argv[2] if len(sys.argv) > 2 else CHAN_DA_TRAIN


def nap(tap):
    nhan = json.load(open(os.path.join(THU_MUC, "data", "nhan.json")))
    ds = []
    for ten, nguoi in nhan.items():
        if thuoc_tap(ten) not in tap:
            continue
        anh = cv2.imread(os.path.join(THU_MUC, "data", "images", ten))
        ds += [(anh, v["khung"], np.array(v["chan"], np.float32), ben) for ben, v in nguoi.items()]
    return ds


def mau(ds, bien_doi):
    """Cat anh + bien doi ngau nhien (xe dich, phong to, lat ngang, sang toi)."""
    X, Y = [], []
    for anh, khung, chan, _ in ds:
        o = o_cat(khung, 1 + np.random.uniform(-0.1, 0.25), *np.random.uniform(-0.08, 0.08, 2)) if bien_doi else o_cat(khung)
        a, y = cat_anh(anh, o), (chan - [o[0], o[1]]) / o[2]
        if bien_doi:
            if np.random.rand() < 0.5:
                a = a[:, ::-1]
                y = np.stack([1 - y[1, 0:1], 1 - y[0, 0:1]]), y[::-1, 1:2]
                y = np.concatenate(y, 1)
            a = np.clip(a * np.random.uniform(0.75, 1.25) + np.random.uniform(-15, 15), 0, 255)
        X.append(a); Y.append(y)
    return sang_tensor(X), torch.tensor(np.stack(Y), dtype=torch.float32)


def ham_loi(ra, y):
    diem = lay_diem(ra)
    # ban do mong muon: dom sang nho quanh ban chan
    vt = (torch.arange(64) + 0.5) / 64
    g = torch.exp(-((vt[None, None, None, :] - y[:, :, None, None, 0]) ** 2 + (vt[None, None, :, None] - y[:, :, None, None, 1]) ** 2) / (2 * 0.025 ** 2))
    g = g.flatten(2); g = g / (g.sum(-1, keepdim=True) + 1e-6)
    return F.l1_loss(diem, y) * 5 - (g * ra.flatten(2).log_softmax(-1)).sum(-1).mean() * 0.2


def sai_so(model, ds):
    model.eval()
    X, Y = mau(ds, False)
    with torch.no_grad():
        d = lay_diem(torch.cat([model(x) for x in X.split(64)]))
    canh = torch.tensor([o_cat(k)[2] for _, k, _, _ in ds])
    return ((d - Y).norm(dim=-1).mean(1) * canh).numpy()


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0)
    train, val = nap(["train"]), nap(["val"])
    print("train", len(train), "nguoi, val", len(val), "nguoi", flush=True)
    model = MangChan()
    toi_uu = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    BATCH = 32
    lich = torch.optim.lr_scheduler.OneCycleLR(toi_uu, 4e-3, total_steps=SO_VONG * (len(train) // BATCH))
    tot, nhat_ky, t0 = 1e9, [], time.time()
    for vong in range(1, SO_VONG + 1):
        model.train(); thu_tu = np.random.permutation(len(train)); tong = 0
        for i in range(len(train) // BATCH):
            x, y = mau([train[j] for j in thu_tu[i * BATCH:(i + 1) * BATCH]], True)
            loi = ham_loi(model(x), y)
            toi_uu.zero_grad(); loi.backward(); toi_uu.step(); lich.step(); tong += loi.item()
        s = sai_so(model, val)
        nhat_ky.append([vong, tong / (len(train) // BATCH), float(s.mean())])
        if s.mean() < tot:
            tot = float(s.mean()); torch.save(model.state_dict(), FILE_RA)
        if vong % 5 == 0 or vong == 1:
            print(f"vong {vong:3d}  loi {nhat_ky[-1][1]:.3f}  val lech TB {s.mean():.2f} px, trung vi {np.median(s):.2f} px  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(nhat_ky, open(os.path.join(THU_MUC, "ket_qua", "nhat_ky_chan.json"), "w"))
    print("tot nhat:", round(tot, 2), "px")
