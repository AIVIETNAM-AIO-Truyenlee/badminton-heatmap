# Buoc 1: click 4 goc san theo thu tu: tren-trai, tren-phai, duoi-phai, duoi-trai
# Click vao MEP NGOAI cua vach. Phim r: click lai, Enter: luu.
import json

import cv2
import numpy as np

from cau_hinh import *


def tao_anh_nen():
    """Lay 40 khung rai deu roi lay trung vi -> nguoi bien mat, chi con san trong."""
    cap = cv2.VideoCapture(VIDEO)
    tong = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ds = []
    for i in np.linspace(0, tong - 10, 40).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, k = cap.read()
        if ok:
            ds.append(cv2.resize(k, (RONG, CAO), interpolation=cv2.INTER_AREA))
    ds = np.array(ds)
    # lam tung dai ngang cho do ton RAM
    return np.vstack([np.median(ds[:, y:y + 90], axis=0) for y in range(0, CAO, 90)]).astype(np.uint8)


def ve_san(anh, H):
    """Ve lai cac vach san chuan len hinh de xem 4 goc da khop chua."""
    nguoc = np.linalg.inv(H)
    r, d = SAN_RONG, SAN_DAI
    vach = [((0, 0), (r, 0)), ((r, 0), (r, d)), ((r, d), (0, d)), ((0, d), (0, 0)),
            ((0.46, 0), (0.46, d)), ((r - 0.46, 0), (r - 0.46, d)),
            ((0, 0.76), (r, 0.76)), ((0, d - 0.76), (r, d - 0.76)),
            ((0, LUOI - 1.98), (r, LUOI - 1.98)), ((0, LUOI + 1.98), (r, LUOI + 1.98)),
            ((r / 2, 0), (r / 2, LUOI - 1.98)), ((r / 2, LUOI + 1.98), (r / 2, d))]
    for a, b in vach:
        p = doi_toa_do(nguoc, [a, b]).round().astype(int)
        cv2.line(anh, tuple(map(int, p[0])), tuple(map(int, p[1])), (0, 0, 255), 1, cv2.LINE_AA)
    return anh


if __name__ == "__main__":
    nen = tao_anh_nen()
    cv2.imwrite(FILE_NEN, nen)
    goc = []

    def click(su_kien, x, y, *_):
        if su_kien == cv2.EVENT_LBUTTONDOWN and len(goc) < 4:
            goc.append([x, y])

    cv2.namedWindow("chon 4 goc san")
    cv2.setMouseCallback("chon 4 goc san", click)
    while True:
        anh = nen.copy()
        for g in goc:
            cv2.circle(anh, tuple(g), 4, (0, 0, 255), 1)
        cv2.imshow("chon 4 goc san", anh)
        phim = cv2.waitKey(30)
        if phim == ord("r"):
            goc.clear()
        if phim == 13 and len(goc) == 4:
            break
    cv2.destroyAllWindows()
    json.dump({"goc": goc}, open(FILE_SAN, "w"))
    cv2.imwrite(os.path.join(THU_MUC, "ket_qua", "kiem_tra_san.jpg"), ve_san(nen.copy(), doc_san()))
    print("Da luu 4 goc:", goc)
