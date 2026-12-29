# Cac thong so dung chung cho ca bai
import json
import os

import cv2
import numpy as np

THU_MUC = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(THU_MUC, "..", "1228(1).mp4")   # doi lai duong dan neu de video cho khac

# thu nho khung hinh cho may chay nhe hon (video goc la 1920x1080)
RONG, CAO = 1280, 720

# kich thuoc san cau long (met), goc toa do la goc tren ben trai trong hinh
SAN_RONG, SAN_DAI = 6.1, 13.4
LUOI = SAN_DAI / 2

# duoc phep dung ngoai vach bao nhieu met thi van tinh la van dong vien
LE_NGANG, LE_DOC = 0.8, 1.6

FILE_SAN = os.path.join(THU_MUC, "data", "san.json")
FILE_NEN = os.path.join(THU_MUC, "data", "nen_san.png")
NGUOI_DA_TRAIN = os.path.join(THU_MUC, "models", "model_nguoi.pt")
CHAN_DA_TRAIN = os.path.join(THU_MUC, "models", "model_chan.pt")


def doc_san():
    """Doc 4 goc san da click, tra ve ma tran doi tu pixel sang met."""
    goc = np.array(json.load(open(FILE_SAN))["goc"], dtype=np.float32)
    that = np.array([[0, 0], [SAN_RONG, 0], [SAN_RONG, SAN_DAI], [0, SAN_DAI]], dtype=np.float32)
    H, _ = cv2.findHomography(goc, that)
    return H


def doi_toa_do(H, diem):
    """diem: danh sach (x, y) tren hinh -> (x, y) met tren san."""
    diem = np.array(diem, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(diem, H).reshape(-1, 2)


def trong_san(p):
    return -LE_NGANG <= p[0] <= SAN_RONG + LE_NGANG and -LE_DOC <= p[1] <= SAN_DAI + LE_DOC


_nen = None


def dung_goc_quay(khung):
    """Bo qua khung quay can mat: so voi anh nen san trong, khac nhieu qua thi bo."""
    global _nen
    if _nen is None:
        _nen = cv2.resize(cv2.imread(FILE_NEN), (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
    nho = cv2.resize(khung, (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.abs(nho - _nen).mean() < 20


# chia du lieu theo tung doan 30 giay, de anh test khong nam sat anh train
DOAN_TEST = {4, 11, 18}
DOAN_VAL = {7, 14, 20}


def thuoc_tap(ten_anh):
    doan = int(ten_anh[:5]) // 300      # ten anh = giay * 10
    return "test" if doan in DOAN_TEST else "val" if doan in DOAN_VAL else "train"
