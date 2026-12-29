# Buoc 9: lam video demo < 2 phut: ben trai la video co khung nhan dien, ben phai la heatmap
#   phan 1, 2: hai doan danh binh thuong (chay lai model tung khung hinh)
#   phan 3   : tua nhanh 24 lan ca 10 phut
#   phan 4   : heatmap cuoi cung cua tung nguoi
import importlib
import subprocess
from multiprocessing import Pool

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from cau_hinh import *
from nhan_dien import NhanDien

b8 = importlib.import_module("8_ve_heatmap")

KQ = os.path.join(THU_MUC, "ket_qua")
FPS = 30
MAU = {"Thuy Linh": (60, 200, 255), "Takahashi": (255, 140, 60)}      # BGR
TEN = {"Thuy Linh": "Nguyễn Thùy Linh", "Takahashi": "Asuka Takahashi"}
VID = (904, 508)          # kich thuoc phan video ben trai
SAN = (358, 640)          # kich thuoc heatmap ben phai


def chu(anh, ds):
    """Viet chu co dau: ds = [(x, y, noi dung, co chu, mau RGB)]"""
    p = Image.fromarray(anh[:, :, ::-1])
    v = ImageDraw.Draw(p)
    for x, y, nd, co, mau in ds:
        v.text((x, y), nd, font=ImageFont.truetype("arial.ttf", co), fill=mau)
    return np.array(p)[:, :, ::-1].copy()


def nen_trang(tieu_de, dong2):
    k = np.full((720, 1280, 3), (38, 32, 28), np.uint8)
    return chu(k, [(10, 14, tieu_de, 26, (255, 255, 255)), (10, 52, dong2, 18, (190, 200, 210)),
                   (914, 14, "Heatmap trên sân thật (13,4 x 6,1 m)", 18, (255, 255, 255))])


def ve_nguoi(anh, ds):
    """ds: [(vdv, khung, [chan1, chan2])]"""
    for vdv, k, chan in ds:
        m = MAU[vdv]
        cv2.rectangle(anh, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), m, 2)
        cv2.rectangle(anh, (int(k[0]), int(k[1]) - 22), (int(k[0]) + 11 * len(vdv) + 4, int(k[1])), m, -1)
        cv2.putText(anh, vdv, (int(k[0]) + 3, int(k[1]) - 6), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        for c in chan:
            cv2.circle(anh, (int(c[0]), int(c[1])), 5, (0, 0, 255), -1, cv2.LINE_AA)
    return anh


def ghep(nen, video, diem, hien_tai):
    k = nen.copy()
    k[90:90 + VID[1], 4:4 + VID[0]] = cv2.resize(video, VID, interpolation=cv2.INTER_AREA)
    s = b8.ve_heatmap(diem) if len(diem) else b8.to_mau(b8.dem([(-9, -9)]), 1.0)
    for vdv, (x, y) in hien_tai:
        cv2.circle(s, b8.px(x, y), 13, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(s, b8.px(x, y), 10, MAU[vdv], -1, cv2.LINE_AA)
    k[52:52 + SAN[1], 914:914 + SAN[0]] = cv2.resize(s, SAN, interpolation=cv2.INTER_AREA)
    return k


def mo_ghi(ten):
    return subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", os.path.join(KQ, ten)], stdin=subprocess.PIPE)


def phan_danh(ts):
    """Chay model tren mot doan video toc do thuong."""
    ten, tu, dai = ts
    torch.set_num_threads(3)
    nd = NhanDien()
    vdv = {(round(d["giay"] * 5), d["ben"]): d["vdv"] for d in b8.doc_csv()}      # ten lay tu file csv
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_MSEC, tu * 1000)
    ghi, diem, nguoi = mo_ghi(ten), [], []
    nen = nen_trang("Nhận diện vận động viên và vị trí bàn chân", "Khung: vận động viên.  Chấm đỏ: 2 bàn chân.  Tốc độ thường")
    for i in range(int(dai * FPS)):
        ok, a = cap.read()
        if not ok:
            break
        a = cv2.resize(a, (RONG, CAO), interpolation=cv2.INTER_AREA)
        if i % 2 == 0:                                      # 15 lan/giay la du muot
            n = nd.tim(a) if dung_goc_quay(a) else {}
            ten_ben = {b: vdv.get((int((tu + i / FPS) * 5), b)) for b in ("xa", "gan")}
            for b, q in (("xa", "gan"), ("gan", "xa")):       # neu thieu 1 nguoi thi suy ra tu nguoi kia
                ten_ben[b] = ten_ben[b] or ("Takahashi" if ten_ben[q] == "Thuy Linh" else "Thuy Linh")
            nguoi = [(ten_ben[b], v["khung"], v["chan"], v["san"]) for b, v in n.items()]
        if i % 6 == 0:
            diem += [tuple(v[3]) for v in nguoi]
        ghi.stdin.write(ghep(nen, ve_nguoi(a, [v[:3] for v in nguoi]), diem, [(v[0], v[3]) for v in nguoi]).tobytes())
    ghi.stdin.close(); ghi.wait()


def phan_tua(ts):
    """Tua nhanh 24 lan, lay toa do tu file csv."""
    ten, tu, den = ts
    ds = b8.doc_csv()
    theo_giay = {}
    for d in ds:
        theo_giay.setdefault(round(d["giay"] * 5), []).append(d)
    cap = cv2.VideoCapture(VIDEO)
    diem = [(d["san_x"], d["san_y"]) for d in ds if d["giay"] < tu]
    ghi, cu = mo_ghi(ten), round(tu * 5)
    BUOC = 4                                                # moi hinh cach nhau 0.8 giay, 30 hinh/giay -> nhanh 24 lan
    for c in range(round(tu * 5), round(den * 5), BUOC):
        for q in range(cu, c + 1):
            diem += [(d["san_x"], d["san_y"]) for d in theo_giay.get(q, [])] if q >= round(tu * 5) else []
        cu = c + 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, c * 6)
        ok, a = cap.read()
        if not ok:
            break
        a = cv2.resize(a, (RONG, CAO), interpolation=cv2.INTER_AREA)
        n = theo_giay.get(c, [])
        ve_nguoi(a, [(d["vdv"], (d["x1"], d["y1"], d["x2"], d["y2"]), [(d["chan1_x"], d["chan1_y"]), (d["chan2_x"], d["chan2_y"])]) for d in n])
        nen = nen_trang("Tua nhanh cả 10 phút", f"Thời gian đã thống kê: {c // 300}:{c // 5 % 60:02d}   -   số điểm: {len(diem)}")
        hinh = ghep(nen, a, diem, [(d["vdv"], (d["san_x"], d["san_y"])) for d in n]).tobytes()
        ghi.stdin.write(hinh)
    ghi.stdin.close(); ghi.wait()


def phan_cuoi(ten):
    k = np.full((720, 1280, 3), (38, 32, 28), np.uint8)
    dong = [(40, 20, "Kết quả sau 10 phút", 32, (255, 255, 255)),
            (40, 64, "Đã xoay về cùng một nửa sân vì hai người đổi sân sau mỗi set. Lưới ở phía trên.", 18, (190, 200, 210))]
    for i, (v, f) in enumerate((("Thuy Linh", "thuy_linh"), ("Takahashi", "takahashi"))):
        a = cv2.imread(os.path.join(KQ, f"heatmap_{f}.png"))
        cao = 560
        a = cv2.resize(a, (int(a.shape[1] * cao / a.shape[0]), cao), interpolation=cv2.INTER_AREA)
        x = 640 * i + (640 - a.shape[1]) // 2
        k[140:140 + cao, x:x + a.shape[1]] = a
        dong.append((x, 106, TEN[v], 24, (255, 255, 255)))
    k = chu(k, dong)
    ghi = mo_ghi(ten)
    for _ in range(9 * FPS):
        ghi.stdin.write(k.tobytes())
    ghi.stdin.close(); ghi.wait()


def lam(v):
    v[0](v[1])


if __name__ == "__main__":
    viec = [(phan_danh, ("p1.mp4", 8, 24)), (phan_danh, ("p2.mp4", 318, 24)),
            (phan_tua, ("p3a.mp4", 0, 300)), (phan_tua, ("p3b.mp4", 300, 600)), (phan_cuoi, "p4.mp4")]
    with Pool(3) as p:
        p.map(lam, viec, chunksize=1)
    ds = [f"p{i}.mp4" for i in ("1", "2", "3a", "3b", "4")]
    open(os.path.join(KQ, "ds.txt"), "w").write("".join(f"file '{d}'\n" for d in ds))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "ds.txt", "-c", "copy", "-movflags", "+faststart", "video_demo.mp4"], cwd=KQ, check=True)
    for d in ds + ["ds.txt"]:
        os.remove(os.path.join(KQ, d))
    print("Da xong ket_qua/video_demo.mp4")
