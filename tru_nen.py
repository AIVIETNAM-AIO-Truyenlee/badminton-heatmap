# Tim nguoi bang cach tru nen: camera dung yen nen lay khung hinh tru di anh san trong,
# cho nao khac nhieu la co nguoi. Dung de ve khung nhap khi gan nhan (khong can model nao co san).
import cv2
import numpy as np

from cau_hinh import *

FILE_KHAN_GIA = os.path.join(THU_MUC, "data", "vung_khan_gia.png")
Y_BANG_QC = 107          # mep tren cua bang quang cao cuoi san (pixel)
_khan_gia = None


def mat_na(anh, nen):
    """Anh trang den: 1 = nguoi, 0 = nen."""
    a, b = anh.astype(np.float32), nen.astype(np.float32)
    khac = np.abs(a - b).max(axis=2)
    # bong do van co mau xanh giong san (do it, xanh nhieu), con da, giay, quan ao thi khong
    do_a, do_b = (a[:, :, 2] + 5) / (a[:, :, 1] + 5), (b[:, :, 2] + 5) / (b[:, :, 1] + 5)
    toi = a.max(axis=2) < 0.42 * b.max(axis=2)                       # do den, giay den
    nguoi = (khac > 26) & ((np.abs(do_a - do_b) > 0.13) | toi | (a.min(axis=2) > 150))
    # cho co vach trang / mep luoi hay bi nhieu nen phai khac han moi tinh
    vach = cv2.dilate(((do_b > 0.72) & (b.min(axis=2) > 90)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(vach, khac > 75, nguoi).astype(np.uint8)


def vung_khan_gia():
    """Phan phia tren bang quang cao co nguoi dung/ngoi, hay cu dong. Cho nao qua nhieu anh khac nen thi bo qua."""
    global _khan_gia
    if _khan_gia is None:
        if os.path.exists(FILE_KHAN_GIA):
            _khan_gia = cv2.imread(FILE_KHAN_GIA, 0) > 0
        else:
            nen = cv2.imread(FILE_NEN)
            thu_muc = os.path.join(THU_MUC, "data", "images")
            tong = np.zeros((CAO, RONG), np.float32)
            ds = sorted(os.listdir(thu_muc))[::3]
            for t in ds:
                tong += mat_na(cv2.imread(os.path.join(thu_muc, t)), nen)
            v = (tong / len(ds) > 0.10).astype(np.uint8)
            v[Y_BANG_QC:] = 0
            v = cv2.dilate(v, np.ones((7, 7), np.uint8))
            cv2.imwrite(FILE_KHAN_GIA, v * 255)
            _khan_gia = v > 0
    return _khan_gia


def pixel_moi_met(H, p):
    """Tai vi tri p tren san (met), 1 met theo chieu ngang dai bao nhieu pixel."""
    q = doi_toa_do(np.linalg.inv(H), [(p[0] - 0.5, p[1]), (p[0] + 0.5, p[1])])
    return abs(q[1][0] - q[0][0])


def tim_khung(anh, nen, H):
    """Tra ve {"xa": [x1, y1, x2, y2], "gan": [...]}"""
    m = mat_na(anh, nen)
    m[vung_khan_gia()] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))          # bo can vot, nhieu nho
    day = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 7), np.uint8))      # noi phan bi mep luoi cat ngang
    n, nhan, tk, _ = cv2.connectedComponentsWithStats(day)
    ung_vien = {}
    for i in range(1, n):
        x, y, r, c, dt = tk[i]
        if dt < 250:
            continue
        # diem thap nhat cua cum -> doi ra vi tri tren san
        ys, xs = np.nonzero(nhan[y:y + c, x:x + r] == i)
        chan_x = x + np.median(xs[ys > c - max(4, 0.1 * c)])
        p = doi_toa_do(H, [(chan_x, y + c)])[0]
        if not trong_san(p):
            continue
        cao = 1.5 * pixel_moi_met(H, p)            # nguoi dung o day thi cao khoang bay nhieu pixel
        if dt < 0.08 * cao * cao:
            continue
        ben = "xa" if p[1] < LUOI else "gan"
        if ben not in ung_vien or dt > ung_vien[ben][0]:
            ung_vien[ben] = (dt, i, y + c, cao)
    kq = {}
    for ben, (dt, i, duoi, cao) in ung_vien.items():
        x, y, r, c, _ = tk[i]
        giu = nhan == i
        # gom them cac cum nho nam sat ngay tren/duoi (dau, ban chan bi tach roi)
        for j in range(1, n):
            xj, yj, rj, cj, dj = tk[j]
            if j != i and 40 < dj < 0.35 * dt and xj + rj / 2 > x - 0.05 * cao and xj + rj / 2 < x + r + 0.05 * cao \
                    and yj > duoi - 1.25 * cao and yj + cj < duoi + 0.12 * cao and yj + cj > y - 0.12 * cao:
                giu |= nhan == j
        # chan bi mep luoi cat roi: gom them cac cum nam ngay ben duoi
        if ben == "xa":
            for j in range(1, n):
                xj, yj, rj, cj, dj = tk[j]
                if j != i and dj > 30 and -6 <= yj - duoi <= 14 and x - 0.2 * cao < xj + rj / 2 < x + r + 0.2 * cao and yj + cj - y < 1.3 * cao:
                    giu |= nhan == j
        g = giu & (m > 0)
        g[:max(0, int(duoi - 1.35 * cao))] = False
        ys, xs = np.nonzero(g)
        if len(ys):
            kq[ben] = [float(v) for v in (np.percentile(xs, 0.2), np.percentile(ys, 0.1), np.percentile(xs, 99.8) + 1, ys.max() + 1)]
    return kq
