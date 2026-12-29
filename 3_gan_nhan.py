# Buoc 3: tao nhan nhap cho anh: khung nguoi (tru nen) va 2 ban chan (goi_y_chan)
# Sau buoc nay phai mo 4_sua_nhan.py xem lai tung anh va sua cho dung.
import json
from multiprocessing import Pool

import cv2

from cau_hinh import *
from goi_y_chan import goi_y
from tru_nen import tim_khung, vung_khan_gia

FILE = os.path.join(THU_MUC, "data", "nhan.json")


def lam(ten):
    anh, nen = cv2.imread(os.path.join(THU_MUC, "data", "images", ten)), cv2.imread(FILE_NEN)
    kq = {}
    for ben, k in tim_khung(anh, nen, doc_san()).items():
        kq[ben] = {"khung": [round(v, 1) for v in k], "chan": [[round(v, 1) for v in p] for p in goi_y(anh, nen, k)]}
    return ten, kq


if __name__ == "__main__":
    if os.path.exists(FILE):
        raise SystemExit("Da co data/nhan.json (da sua tay) - doi ten file do truoc neu muon lam lai tu dau")
    vung_khan_gia()
    with Pool(4) as p:
        d = dict(p.map(lam, sorted(os.listdir(os.path.join(THU_MUC, "data", "images")))))
    json.dump(d, open(FILE, "w"))
    print(len(d), "anh,", sum(len(v) for v in d.values()), "nguoi. Thieu:", [t for t, v in d.items() if len(v) < 2])
