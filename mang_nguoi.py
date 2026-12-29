# Mang CNN tu viet de tim van dong vien trong ca khung hinh.
# Anh vao co 4 lop: 3 lop mau + 1 lop "khac nen bao nhieu" (khung hinh tru anh san trong).
# Anh ra: 1 ban do cho biet tam nguoi nam o dau + 4 ban do khoang cach tu tam toi 4 canh khung.
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mang_chan import khoi

VAO_R, VAO_C = 512, 288      # kich thuoc anh dua vao mang
O = 4                        # moi o tren ban do ra ung voi 4 pixel anh vao
DON_VI = 32.0                # khoang cach toi canh khung chia cho so nay cho de hoc


class MangNguoi(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(khoi(4, 16, 2), khoi(16, 32, 2))         # 1/4
        self.b = nn.Sequential(khoi(32, 48, 2), khoi(48, 48))           # 1/8
        self.c = nn.Sequential(khoi(48, 96, 2), khoi(96, 96))           # 1/16
        self.d = nn.Sequential(khoi(96, 128, 2), khoi(128, 128))        # 1/32
        self.c2, self.b2, self.a2 = khoi(128 + 96, 96), khoi(96 + 48, 64), khoi(64 + 32, 48)
        self.tam = nn.Sequential(khoi(48, 32), nn.Conv2d(32, 1, 1))
        self.canh = nn.Sequential(khoi(48, 32), nn.Conv2d(32, 4, 1))
        nn.init.constant_(self.tam[1].bias, -4.0)                        # luc dau coi nhu khong co ai

    def forward(self, x):
        a = self.a(x); b = self.b(a); c = self.c(b); d = self.d(c)
        to = lambda t, nhu: F.interpolate(t, size=nhu.shape[2:], mode="bilinear", align_corners=False)
        t = self.c2(torch.cat([to(d, c), c], 1))
        t = self.b2(torch.cat([to(t, b), b], 1))
        t = self.a2(torch.cat([to(t, a), a], 1))
        return self.tam(t), self.canh(t)


def lop_vao(anh, nen):
    """2 anh 512x288 -> mang 4 x 288 x 512."""
    khac = np.abs(anh.astype(np.float32) - nen.astype(np.float32)).max(axis=2, keepdims=True)
    x = np.concatenate([(anh.astype(np.float32) / 255 - 0.45) / 0.25, khac / 64 - 0.5], axis=2)
    return x.transpose(2, 0, 1)


def iou(a, b):
    """Do trung nhau cua 2 khung, tu 0 den 1."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    g = w * h
    return g / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - g)


def tim_khung_nguoi(model, anh, nen, nguong=0.3):
    """Tra ve danh sach [x1, y1, x2, y2, do tin] theo toa do anh goc."""
    tl = anh.shape[1] / VAO_R
    nho = lambda z: cv2.resize(z, (VAO_R, VAO_C), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        tam, canh = model(torch.from_numpy(lop_vao(nho(anh), nho(nen))[None]))
    p = tam.sigmoid()
    p = (p * (p == F.max_pool2d(p, 3, 1, 1)))[0, 0].numpy()             # chi giu cac dinh
    canh = canh[0].numpy() * DON_VI
    ds = []
    for i, j in zip(*np.nonzero(p > nguong)):
        x, y = (j + 0.5) * O, (i + 0.5) * O
        l, t, r, b = canh[:, i, j]
        ds.append([float(v) * tl for v in (x - l, y - t, x + r, y + b)] + [float(p[i, j])])
    ds.sort(key=lambda k: -k[4])
    giu = []
    for k in ds:                                                         # bo khung trung nhau
        if all(iou(k, g) < 0.5 for g in giu):
            giu.append(k)
    return giu
