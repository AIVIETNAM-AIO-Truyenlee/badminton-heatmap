# Mang CNN nho tu viet de tim 2 ban chan trong anh cat phan duoi cua van dong vien
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CO = 128   # anh dua vao mang la 128 x 128


def o_cat(khung, le=1.0, dx=0.0, dy=0.0):
    """Tu khung nguoi -> o vuong chua phan chan: (x goc, y goc, canh)."""
    x1, y1, x2, y2 = khung[:4]
    r, c = x2 - x1, y2 - y1
    canh = max(1.2 * r, 0.62 * c) * le
    return (x1 + x2) / 2 - canh / 2 + dx * canh, y2 + 0.07 * c - canh + dy * canh, canh


def cat_anh(anh, o):
    x0, y0, canh = o
    s = CO / canh
    M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
    return cv2.warpAffine(anh, M, (CO, CO), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def khoi(vao, ra, buoc=1):
    return nn.Sequential(nn.Conv2d(vao, ra, 3, buoc, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(inplace=True))


class MangChan(nn.Module):
    """Thu nho anh dan de hieu tong the, roi phong to lai de chi ra vi tri. Ra 2 ban do: chan trai, chan phai."""

    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(khoi(3, 16), khoi(16, 24, 2))          # 64
        self.b = nn.Sequential(khoi(24, 48, 2), khoi(48, 48))         # 32
        self.c = nn.Sequential(khoi(48, 96, 2), khoi(96, 96))         # 16
        self.d = nn.Sequential(khoi(96, 128, 2), khoi(128, 128))      # 8
        self.c2 = khoi(128 + 96, 96)
        self.b2 = khoi(96 + 48, 48)
        self.a2 = khoi(48 + 24, 32)
        self.ra = nn.Conv2d(32, 2, 1)

    def forward(self, x):
        a = self.a(x); b = self.b(a); c = self.c(b); d = self.d(c)
        to = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        t = self.c2(torch.cat([to(d), c], 1))
        t = self.b2(torch.cat([to(t), b], 1))
        t = self.a2(torch.cat([to(t), a], 1))
        return self.ra(t)


def lay_diem(ban_do):
    """Ban do 64x64 -> toa do (0..1) cua moi ban chan, bang trung binh co trong so."""
    n, k, h, w = ban_do.shape
    p = ban_do.flatten(2).softmax(-1).view(n, k, h, w)
    vt = (torch.arange(w, device=p.device) + 0.5) / w
    return torch.stack([(p.sum(2) * vt).sum(-1), (p.sum(3) * vt).sum(-1)], -1)


def sang_tensor(ds_anh):
    x = np.stack(ds_anh)[:, :, :, ::-1].astype(np.float32) / 255
    return torch.from_numpy(((x - 0.45) / 0.25).transpose(0, 3, 1, 2).copy())


def tim_chan(model, anh, ds_khung):
    """Tra ve voi moi nguoi: [[x, y], [x, y]] tren hinh."""
    if not ds_khung:
        return []
    ds_o = [o_cat(k) for k in ds_khung]
    with torch.no_grad():
        d = lay_diem(model(sang_tensor([cat_anh(anh, o) for o in ds_o]))).numpy()
    return [(np.array([o[0], o[1]]) + p * o[2]).tolist() for o, p in zip(ds_o, d)]
