# Buoc 4: xem lai tung anh va sua nhan bang chuot
#   chuot trai : keo diem ban chan / goc khung gan nhat toi cho dung
#   d / a      : anh sau / anh truoc          s : luu          q : luu va thoat
#   python 4_sua_nhan.py test    -> chi xem anh cua tap test
import json
import sys

import cv2
import numpy as np

from cau_hinh import *

FILE = os.path.join(THU_MUC, "data", "nhan.json")
MAU = {"xa": (0, 200, 255), "gan": (255, 120, 0)}


def cac_diem(nguoi):
    """Tat ca diem co the keo: 2 goc khung + 2 ban chan cua moi nguoi."""
    ds = []
    for v in nguoi.values():
        ds += [(v["khung"], 0), (v["khung"], 2), (v["chan"][0], 0), (v["chan"][1], 0)]
    return ds


def ve(anh, nguoi):
    a = anh.copy()
    for ben, v in nguoi.items():
        x1, y1, x2, y2 = [int(q) for q in v["khung"]]
        cv2.rectangle(a, (x1, y1), (x2, y2), MAU[ben], 1)
        for c, m in zip(v["chan"], ((0, 0, 255), (255, 0, 255))):
            cv2.circle(a, (int(c[0]), int(c[1])), 4, m, 1)
    return a


if __name__ == "__main__":
    nhan = json.load(open(FILE))
    ds = [t for t in sorted(nhan) if len(sys.argv) < 2 or thuoc_tap(t) == sys.argv[1]]
    i, giu = 0, None

    def chuot(su_kien, x, y, *_):
        global giu
        if su_kien == cv2.EVENT_LBUTTONDOWN:
            p = cac_diem(nhan[ds[i]])
            kc = [np.hypot(d[k] - x, d[k + 1] - y) for d, k in p]
            giu = p[int(np.argmin(kc))] if min(kc) < 25 else None
        if giu and su_kien in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            giu[0][giu[1]], giu[0][giu[1] + 1] = x, y
        if su_kien == cv2.EVENT_LBUTTONUP:
            giu = None

    cv2.namedWindow("sua nhan")
    cv2.setMouseCallback("sua nhan", chuot)
    while True:
        anh = cv2.imread(os.path.join(THU_MUC, "data", "images", ds[i]))
        a = ve(anh, nhan[ds[i]])
        cv2.putText(a, f"{i + 1}/{len(ds)}  {ds[i]}", (480, 25), 0, 0.6, (0, 255, 255), 2)
        cv2.imshow("sua nhan", a)
        phim = cv2.waitKey(20) & 0xFF
        if phim in (ord("d"), ord("a")):
            i = min(max(i + (1 if phim == ord("d") else -1), 0), len(ds) - 1)
        if phim in (ord("s"), ord("q")):
            json.dump(nhan, open(FILE, "w"))
            print("da luu")
        if phim == ord("q"):
            break
