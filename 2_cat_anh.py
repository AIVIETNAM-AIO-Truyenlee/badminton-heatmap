# Buoc 2: cu 2 giay lay 1 khung hinh trong video de gan nhan
import random
from multiprocessing import Pool

import cv2

from cau_hinh import *


def cat(giay):
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_MSEC, giay * 1000)
    ok, k = cap.read()
    if not ok:
        return 0
    k = cv2.resize(k, (RONG, CAO), interpolation=cv2.INTER_AREA)
    if not dung_goc_quay(k):
        return 0
    cv2.imwrite(os.path.join(THU_MUC, "data", "images", f"{int(giay * 10):05d}.jpg"), k, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return 1


if __name__ == "__main__":
    random.seed(0)
    # xe dich ngau nhien mot chut de khong bi trung nhip
    moc = [t + random.random() * 1.5 for t in range(0, 624, 2)]
    with Pool(4) as p:
        print("So anh da cat:", sum(p.map(cat, moc)))
