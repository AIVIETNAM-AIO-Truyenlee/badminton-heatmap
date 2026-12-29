# Buoc 8: doc toa_do.csv roi ve heatmap tren mat san chuan
import csv

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from cau_hinh import *

TL = 60            # 1 met = 60 pixel
LE = 1.6           # ve them 1.6 m ngoai vach
DO_NHOE = 0.22     # lam mem heatmap, met
MAU_SAN = (74, 122, 62)


def px(x, y):
    return int(round((x + LE) * TL)), int(round((y + LE) * TL))


def ve_vach(anh):
    """Ve cac vach san cau long theo kich thuoc chuan."""
    r, d = SAN_RONG, SAN_DAI
    vach = [((0, 0), (r, 0)), ((r, 0), (r, d)), ((r, d), (0, d)), ((0, d), (0, 0)),
            ((0.46, 0), (0.46, d)), ((r - 0.46, 0), (r - 0.46, d)),
            ((0, 0.76), (r, 0.76)), ((0, d - 0.76), (r, d - 0.76)),
            ((0, LUOI - 1.98), (r, LUOI - 1.98)), ((0, LUOI + 1.98), (r, LUOI + 1.98)),
            ((r / 2, 0), (r / 2, LUOI - 1.98)), ((r / 2, LUOI + 1.98), (r / 2, d))]
    for a, b in vach:
        cv2.line(anh, px(*a), px(*b), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(anh, px(-0.25, LUOI), px(r + 0.25, LUOI), (40, 40, 40), 4)      # luoi
    return anh


def dem(diem):
    """Dem so lan dung o moi o vuong nho tren san roi lam mem."""
    h, w = int((SAN_DAI + 2 * LE) * TL), int((SAN_RONG + 2 * LE) * TL)
    o = np.zeros((h // 4, w // 4), np.float32)
    for x, y in diem:
        i, j = int((y + LE) * TL / 4), int((x + LE) * TL / 4)
        if 0 <= i < o.shape[0] and 0 <= j < o.shape[1]:
            o[i, j] += 1
    return cv2.resize(gaussian_filter(o, DO_NHOE * TL / 4), (w, h), interpolation=cv2.INTER_CUBIC).clip(0)


def to_mau(m, tran=None):
    """Mat do -> anh san co phu mau: xanh duong (it) -> xanh la -> vang -> do (nhieu)."""
    san = np.full((*m.shape, 3), MAU_SAN, np.uint8)
    tran = tran or np.percentile(m[m > m.max() * 0.02], 99.5)
    v = np.clip(m / tran, 0, 1) ** 0.6           # mu 0.6 de cho it nguoi dung van thay duoc
    mau = cv2.applyColorMap((40 + v * 200).astype(np.uint8), cv2.COLORMAP_JET)
    phu = (np.clip((v - 0.10) / 0.08, 0, 1) * 0.85)[:, :, None]
    return ve_vach((san * (1 - phu) + mau * phu).astype(np.uint8))


def ve_heatmap(diem):
    return to_mau(dem(diem))


def ve_nhat(d):
    """Doi toa do ve cung mot nua san (nua duoi) vi 2 nguoi co doi san giua cac set."""
    x, y = d["san_x"], d["san_y"]
    return (x, y) if y > LUOI else (SAN_RONG - x, SAN_DAI - y)


def doc_csv():
    ds = []
    for d in csv.DictReader(open(os.path.join(THU_MUC, "ket_qua", "toa_do.csv"))):
        ds.append({k: (v if k in ("ben", "vdv") else float(v)) for k, v in d.items()})
    return ds


def thong_ke(diem):
    """Phan tram thoi gian o tren (gan luoi), giua va cuoi san; trai/phai."""
    a = np.array(diem)
    cach_luoi = a[:, 1] - LUOI
    return {"gan luoi (<2 m)": (cach_luoi < 2).mean() * 100,
            "giua san (2-4.5 m)": ((cach_luoi >= 2) & (cach_luoi < 4.5)).mean() * 100,
            "cuoi san (>4.5 m)": (cach_luoi >= 4.5).mean() * 100,
            "nua trai": (a[:, 0] < SAN_RONG / 2).mean() * 100,
            "vi tri TB (x, cach luoi)": (round(float(a[:, 0].mean()), 2), round(float(cach_luoi.mean()), 2))}


if __name__ == "__main__":
    kq = os.path.join(THU_MUC, "ket_qua")
    ds = doc_csv()
    cv2.imwrite(os.path.join(kq, "heatmap_ca_san.png"), ve_heatmap([(d["san_x"], d["san_y"]) for d in ds]))
    for ten, file in (("Thuy Linh", "thuy_linh"), ("Takahashi", "takahashi")):
        diem = [ve_nhat(d) for d in ds if d["vdv"] == ten]
        anh = ve_heatmap(diem)[px(0, LUOI - 0.6)[1]:]        # chi lay nua san cua nguoi do
        cv2.imwrite(os.path.join(kq, f"heatmap_{file}.png"), anh)
        print(ten, len(diem), "diem")
        for k, v in thong_ke(diem).items():
            print("   ", k, v if isinstance(v, tuple) else f"{v:.0f}%")
