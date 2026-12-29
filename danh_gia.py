# Cham diem tren 45 anh test (nam o 3 doan video khong dung de train)
import json

import cv2
import numpy as np

from cau_hinh import *
from mang_nguoi import iou
from nhan_dien import NhanDien

nd = NhanDien()
nhan = json.load(open(os.path.join(THU_MUC, "data", "nhan.json")))
tong = dung = thua = 0
trung, bang = [], []
for ten, nguoi in nhan.items():
    if thuoc_tap(ten) != "test":
        continue
    r = nd.tim(cv2.imread(os.path.join(THU_MUC, "data", "images", ten)))
    for ben, v in nguoi.items():
        tong += 1
        if ben not in r or iou(v["khung"], r[ben]["khung"]) < 0.5:
            print("tim sai/sot:", ten, ben)
            continue
        dung += 1
        trung.append(iou(v["khung"], r[ben]["khung"]))
        that = doi_toa_do(nd.H, v["chan"]).mean(axis=0)
        bang.append([ben == "xa", *(np.linalg.norm(r[ben][c] - that) * 100 for c in ("san", "day"))])
    thua += len([b for b in r if b not in nguoi or iou(nguoi[b]["khung"], r[b]["khung"]) < 0.5])
b = np.array(bang)
kq = {"so nguoi": tong, "tim dung": dung, "khung thua": thua, "do trung TB": round(float(np.mean(trung)), 3)}
for ten, loc in (("ca san", b[:, 0] >= 0), ("nua gan", b[:, 0] == 0), ("nua xa", b[:, 0] == 1)):
    for j, c in ((1, "mang tim chan"), (2, "giua canh duoi khung")):
        e = b[loc, j]
        kq[f"{ten} - {c}"] = f"TB {e.mean():.0f} cm, trung vi {np.median(e):.0f} cm, 90% duoi {np.percentile(e, 90):.0f} cm"
for k, v in kq.items():
    print(f"{k:32s} {v}")
json.dump(kq, open(os.path.join(THU_MUC, "ket_qua", "danh_gia.json"), "w"), indent=1)
