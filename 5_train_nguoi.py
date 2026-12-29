# Buoc 5: train mang tim van dong vien (tu viet, train tu dau, khong dung model co san)
import json
import sys
import time

import cv2
import numpy as np
import torch

from cau_hinh import *
from mang_nguoi import *

SO_VONG = int(sys.argv[1]) if len(sys.argv) > 1 else 50
FILE_RA = sys.argv[2] if len(sys.argv) > 2 else NGUOI_DA_TRAIN
NEN = cv2.imread(FILE_NEN)
TL = RONG / VAO_R


def nap(tap):
    nhan = json.load(open(os.path.join(THU_MUC, "data", "nhan.json")))
    return [(cv2.imread(os.path.join(THU_MUC, "data", "images", t)), [v["khung"] for v in p.values()]) for t, p in nhan.items() if thuoc_tap(t) == tap]


def mau(ds):
    """Bien doi ngau nhien (phong to, xe dich, lat ngang, sang toi) ca anh lan nen, roi tao dap an."""
    X, tam, canh, co = [], [], [], []
    H, W = VAO_C // O, VAO_R // O
    vx, vy = np.meshgrid((np.arange(W) + 0.5) * O, (np.arange(H) + 0.5) * O)
    for anh, khung in ds:
        s = np.random.uniform(0.85, 1.25) / TL
        M = np.float32([[s, 0, VAO_R / 2 - s * (RONG / 2 + np.random.uniform(-90, 90))], [0, s, VAO_C / 2 - s * (CAO / 2 + np.random.uniform(-50, 50))]])
        lat = np.random.rand() < 0.5
        if lat:
            M[0] = [-M[0, 0], 0, VAO_R - M[0, 2]]
        a, n = [cv2.warpAffine(z, M, (VAO_R, VAO_C), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE) for z in (anh, NEN)]
        g, c = np.random.uniform(0.75, 1.25), np.random.uniform(-15, 15)
        a, n = [np.clip(z.astype(np.float32) * g + c, 0, 255) for z in (a, n)]
        n = n + np.random.normal(0, 3, n.shape)
        t, k4, m = np.zeros((H, W), np.float32), np.zeros((4, H, W), np.float32), np.zeros((H, W), np.float32)
        for k in khung:
            x1, x2 = sorted((M[0, 0] * k[0] + M[0, 2], M[0, 0] * k[2] + M[0, 2]))
            y1, y2 = M[1, 1] * k[1] + M[1, 2], M[1, 1] * k[3] + M[1, 2]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if not (0 <= cx < VAO_R and 0 <= cy < VAO_C):
                continue
            i, j = int(cy / O), int(cx / O)
            sx, sy = max(4.0, (x2 - x1) * 0.12), max(4.0, (y2 - y1) * 0.12)
            dom = np.exp(-((vx - vx[i, j]) ** 2 / (2 * sx ** 2) + (vy - vy[i, j]) ** 2 / (2 * sy ** 2)))
            gan = (dom > 0.3) & (dom > t)
            t = np.maximum(t, dom)
            k4[:, gan] = np.stack([vx - x1, vy - y1, x2 - vx, y2 - vy])[:, gan] / DON_VI
            m[gan] = dom[gan]
        X.append(lop_vao(a, n)); tam.append(t); canh.append(k4); co.append(m)
    return [torch.from_numpy(np.stack(z).astype(np.float32)) for z in (X, tam, canh, co)]


def ham_loi(ra, tam, canh, co):
    p = ra[0][:, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
    dung = tam > 0.999
    # o dung tam nguoi thi phai cao, o xa thi phai thap, o gan tam thi phat nhe
    l1 = -(((1 - p) ** 2) * p.log())[dung].sum() - (((1 - tam) ** 4) * (p ** 2) * (1 - p).log())[~dung].sum()
    l2 = ((ra[1] - canh).abs() * co[:, None]).sum() / (co.sum() * 4 + 1e-6)
    return l1 / max(1, int(dung.sum())) + 2 * l2


def cham(model, ds):
    """Ti le tim dung (trung >= 0.5), so khung thua, do trung trung binh."""
    model.eval(); tong = dung = thua = 0; tr = []
    for anh, khung in ds:
        r = tim_khung_nguoi(model, anh, NEN)
        for k in khung:
            m = max([iou(k, q) for q in r], default=0)
            tong += 1; dung += m >= 0.5; tr.append(m)
        thua += sum(max(iou(k, q) for k in khung) < 0.5 for q in r)
    return dung / tong, thua, float(np.mean(tr))


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0)
    train, val = nap("train"), nap("val")
    print("train", len(train), "anh, val", len(val), "anh", flush=True)
    model = MangNguoi()
    BATCH = 8
    toi_uu = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    lich = torch.optim.lr_scheduler.OneCycleLR(toi_uu, 3e-3, total_steps=SO_VONG * (len(train) // BATCH))
    tot, nhat_ky, t0 = 0, [], time.time()
    for vong in range(1, SO_VONG + 1):
        model.train(); thu_tu = np.random.permutation(len(train)); tong = 0; n = len(train) // BATCH
        for i in range(n):
            x, *y = mau([train[j] for j in thu_tu[i * BATCH:(i + 1) * BATCH]])
            loi = ham_loi(model(x), *y)
            toi_uu.zero_grad(); loi.backward(); toi_uu.step(); lich.step(); tong += loi.item()
        if vong % 2 == 0 or vong == SO_VONG:
            td, thua, tr = cham(model, val)
            nhat_ky.append([vong, tong / n, td, thua, tr])
            print(f"vong {vong:3d}  loi {tong / n:.3f}  val: tim dung {td * 100:.0f}%, thua {thua}, trung {tr:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            if td + tr - thua * 0.01 > tot:
                tot = td + tr - thua * 0.01; torch.save(model.state_dict(), FILE_RA)
    json.dump(nhat_ky, open(os.path.join(THU_MUC, "ket_qua", "nhat_ky_nguoi.json"), "w"))
