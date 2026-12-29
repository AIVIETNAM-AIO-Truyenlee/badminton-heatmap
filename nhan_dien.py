# Ghep 2 mang lai: mot khung hinh -> vi tri 2 van dong vien tren san (met)
import cv2
import numpy as np
import torch

from cau_hinh import *
from mang_chan import MangChan, tim_chan
from mang_nguoi import MangNguoi, tim_khung_nguoi


class NhanDien:
    def __init__(self):
        self.nguoi, self.chan = MangNguoi(), MangChan()
        self.nguoi.load_state_dict(torch.load(NGUOI_DA_TRAIN, map_location="cpu"))
        self.chan.load_state_dict(torch.load(CHAN_DA_TRAIN, map_location="cpu"))
        self.nguoi.eval(); self.chan.eval()
        self.nen, self.H = cv2.imread(FILE_NEN), doc_san()

    def tim(self, anh):
        """anh 1280x720 -> {"xa": {...}, "gan": {...}}, moi nua san toi da 1 nguoi."""
        ds = tim_khung_nguoi(self.nguoi, anh, self.nen)
        chon = {}
        for k, c in zip(ds, tim_chan(self.chan, anh, ds)):
            p = doi_toa_do(self.H, c).mean(axis=0)        # diem giua 2 ban chan, tinh bang met
            if not trong_san(p):
                continue                                  # trong tai, nguoi ngoi ngoai san...
            ben = "xa" if p[1] < LUOI else "gan"
            if ben not in chon or k[4] > chon[ben]["khung"][4]:
                day = doi_toa_do(self.H, [((k[0] + k[2]) / 2, k[3])])[0]      # cach don gian: giua canh duoi khung
                chon[ben] = {"khung": k, "chan": c, "san": p, "day": day, "sang": mau_ao(anh, k)}
        return chon


def mau_ao(anh, k):
    """Do sang phan ao (tinh tu 20% den 45% chieu cao khung)."""
    x1, y1, x2, y2 = k[:4]
    r, c = x2 - x1, y2 - y1
    ao = anh[int(max(0, y1 + 0.2 * c)):int(y1 + 0.45 * c), int(max(0, x1 + 0.3 * r)):int(x2 - 0.3 * r)]
    return float(np.median(cv2.cvtColor(ao, cv2.COLOR_BGR2GRAY))) if ao.size else 0.0


def dat_ten(ds, nua_cua_so=10):
    """Phan biet 2 nguoi bang mau ao: ao trang la Thuy Linh, ao den la Takahashi.
    Mot khung hinh rieng le de bi nham, nen so do sang ao trong 20 giay xung quanh roi moi quyet dinh.
    ds: danh sach dict co "giay", "ben", "sang"; ham nay ghi them "vdv"."""
    sang = {}
    for d in ds:
        sang.setdefault(d["giay"], {})[d["ben"]] = d["sang"]
    t = np.array(sorted(g for g in sang if len(sang[g]) == 2))
    lech = np.array([sang[g]["gan"] - sang[g]["xa"] for g in t])
    trang = np.array([np.median(lech[np.abs(t - g) <= nua_cua_so]) > 0 for g in t])      # nua gan mac ao trang?
    # chinh lai luc doi san cho sat: chon diem ma truoc do mot nguoi, sau do nguoi kia ro nhat
    tong = np.cumsum(lech)
    for i in np.flatnonzero(trang[1:] != trang[:-1]) + 1:
        sau = trang[i]
        o = np.flatnonzero(np.abs(t - t[i]) <= nua_cua_so)
        j = o[np.argmin(tong[o] if sau else -tong[o])] + 1
        trang[min(i, j):max(i, j)] = sau if j < i else not sau
    for d in ds:
        gan_trang = trang[np.argmin(np.abs(t - d["giay"]))]
        d["vdv"] = "Thuy Linh" if gan_trang == (d["ben"] == "gan") else "Takahashi"
    return ds
