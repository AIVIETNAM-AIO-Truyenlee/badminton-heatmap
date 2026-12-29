# Buoc 7: chay het 10 phut video, moi giay lay 5 khung hinh, ghi vi tri 2 VDV ra file csv
# Chia video thanh nhieu doan chay cung luc cho nhanh:  python 7_chay_video.py 4
import csv
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import torch

from cau_hinh import *
from nhan_dien import NhanDien, dat_ten

SO_PHUT = 10
MOI_GIAY = 5
COT = ["giay", "ben", "vdv", "x1", "y1", "x2", "y2", "tin", "chan1_x", "chan1_y", "chan2_x", "chan2_y", "san_x", "san_y", "day_x", "day_y", "sang"]


def chay_doan(ts):
    tu, den, so_luong = ts
    torch.set_num_threads(so_luong)
    nd = NhanDien()
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    buoc = round(fps / MOI_GIAY)
    f = round(tu * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    dong, bo, tong = [], [], 0
    while f < round(den * fps) and cap.grab():
        if f % buoc == 0:
            tong += 1
            anh = cv2.resize(cap.retrieve()[1], (RONG, CAO), interpolation=cv2.INTER_AREA)
            if dung_goc_quay(anh):
                for ben, v in nd.tim(anh).items():
                    dong.append([round(f / fps, 2), ben, "", *[round(q, 1) for q in v["khung"][:4]], round(v["khung"][4], 3),
                                 *np.round(np.ravel(v["chan"]), 1).tolist(), *v["san"].round(3).tolist(), *v["day"].round(3).tolist(), round(v["sang"])])
            else:
                bo.append(round(f / fps, 1))
        f += 1
    return dong, bo, tong


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    moc = np.linspace(0, SO_PHUT * 60, n + 1)
    viec = [(a, b, max(1, 8 // n)) for a, b in zip(moc[:-1], moc[1:])]
    if n == 1:
        kq = [chay_doan(viec[0])]
    else:
        with Pool(n) as p:
            kq = p.map(chay_doan, viec)
    dong = [dict(zip(COT, d)) for d in sorted(sum([k[0] for k in kq], []))]
    dat_ten(dong)
    with open(os.path.join(THU_MUC, "ket_qua", "toa_do.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COT); w.writeheader(); w.writerows(dong)
    print("So khung hinh da xet:", sum(k[2] for k in kq), "- bo qua vi khac goc quay:", sum([k[1] for k in kq], []), "- so dong ghi ra:", len(dong))
