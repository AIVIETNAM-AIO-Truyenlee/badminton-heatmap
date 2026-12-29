# Goi y vi tri 2 ban chan de gan nhan cho nhanh:
# camera dung yen nen lay khung hinh tru di anh san trong se con lai hinh nguoi,
# sau do tim 2 diem xa than nguoi nhat o nua duoi (= 2 ban chan).
import cv2
import numpy as np


def tach_nguoi(anh, nen, k):
    x1, y1, x2, y2 = k
    a = anh[y1:y2, x1:x2].astype(np.float32)
    b = nen[y1:y2, x1:x2].astype(np.float32)
    khac = np.abs(a - b).max(axis=2)
    # bong do van co mau xanh giong san (do it, xanh nhieu), con da va giay thi khong
    do_a, do_b = (a[:, :, 2] + 5) / (a[:, :, 1] + 5), (b[:, :, 2] + 5) / (b[:, :, 1] + 5)
    toi = a.max(axis=2) < 0.42 * b.max(axis=2)          # do den, giay den
    m = (khac > 26) & ((do_a - do_b > 0.13) | toi | (a.min(axis=2) > 150))
    # cho co vach trang / mep luoi thi hinh hay bi nhieu nen phai khac han moi tinh
    vach = cv2.dilate((do_b > 0.72).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    m = np.where(vach, khac > 75, m).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, nhan, tk, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return m
    lon = 1 + np.argmax(tk[1:, 4])
    giu = np.zeros_like(m)
    for i in range(1, n):
        if i == lon or tk[i, 4] > 0.03 * tk[lon, 4]:
            giu[nhan == i] = 1
    return giu


def goi_y(anh, nen, khung):
    """Tra ve [[x, y], [x, y]] - chan ben trai va ben phai trong hinh."""
    x1, y1, x2, y2 = khung[:4]
    r, c = x2 - x1, y2 - y1
    k = [max(0, int(x1 - 0.08 * r)), max(0, int(y1)), min(anh.shape[1], int(x2 + 0.08 * r)), min(anh.shape[0], int(y2 + 0.04 * c))]
    m = tach_nguoi(anh, nen, k)
    ys, xs = np.nonzero(m)
    if len(ys) < 50:
        return [[(x1 + x2) / 2, y2]] * 2
    # diem hong: giua nguoi, cach dinh dau khoang 50% chieu cao
    giua = (ys > 0.4 * c) & (ys < 0.6 * c)
    hx = np.median(xs[giua]) if giua.any() else np.median(xs)
    hy = 0.5 * c
    duoi = ys > 0.68 * c
    if duoi.sum() < 10:
        return [[(x1 + x2) / 2, y2]] * 2
    X, Y = xs[duoi].astype(float), ys[duoi].astype(float)
    # uu tien diem thap, cong them mot it do xa theo chieu ngang
    diem = (Y - hy) + 0.45 * np.abs(X - hx)
    i = np.argmax(diem)
    kc = np.hypot(X - X[i], (Y - Y[i]))
    con = kc > 0.13 * c
    # chan thu hai phai la dau mut: trong vung nho quanh no khong co diem nao thap hon
    j = i
    if con.any():
        idx = np.nonzero(con)[0]
        for q in idx[np.argsort(-diem[idx])]:
            gan = np.hypot(X - X[q], Y - Y[q]) < 0.07 * c
            if diem[gan].max() <= diem[q] + 1e-6:
                j = q
                break
    kq = []
    for q in (i, j):
        gan = (np.abs(X - X[q]) < 0.07 * c) & (np.abs(Y - Y[q]) < 0.05 * c)
        kq.append([float(X[gan].mean() + k[0]), float(Y[gan].mean() + k[1])])
    return sorted(kq)
