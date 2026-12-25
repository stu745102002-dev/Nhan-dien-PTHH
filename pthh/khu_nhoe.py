"""
PHÁT HIỆN VÀ KHỬ NHOÈ ẢNH (không AI) — dùng trước Phần A của xu_ly_anh.

1) Ước lượng độ nhoè Gaussian (nhoè do lấy nét sai) bằng TỈ SỐ GRADIENT KHI LÀM MỜ LẠI:
   làm mờ ảnh thêm một lần với σ0 đã biết; tại các điểm biên (Canny), tỉ số R = |∇I| / |∇(I * G_σ0)|.
   Biên lý tưởng bị nhoè σ cho  R = sqrt(σ² + σ0²) / σ   =>   σ = σ0 / sqrt(R² − 1).   (lấy trung vị trên mọi điểm biên)
2) Phát hiện rung tay (nhoè chuyển động) theo HƯỚNG GRADIENT: rung theo một hướng làm biên vuông góc với
   hướng đó bị xoá -> năng lượng gradient theo hướng rung giảm mạnh so với hướng vuông góc.
   Độ dài vệt rung ước lượng bằng CEPSTRUM (biến đổi Fourier ngược của log phổ): nhoè chuyển động dài L
   tạo các vạch 0 cách đều trong phổ -> cepstrum có cực tiểu âm tại khoảng cách L theo hướng rung.
3) Khử nhoè bằng LỌC WIENER trong miền tần số:   F̂ = conj(H) / (|H|² + K) · G
   (H = phổ của hàm nhoè PSF, G = phổ ảnh nhoè, K = tỉ số nhiễu/tín hiệu, chống khuếch đại nhiễu).
   K chọn bằng thực nghiệm trên 74 ảnh render làm nhoè (có và không có nhiễu σ=5): K = 0.003 (nhoè Gaussian),
   0.005 (rung tay) cho nhiều PTHH đúng nhất; K lớn hơn khử nhoè yếu đi, bước Otsu phía sau đã lọc được nhiễu.
"""
import cv2
import numpy as np

SIGMA0 = 1.0
NGUONG_NHOE = 1.0      # σ ước lượng >= ngưỡng này thì coi là ảnh nhoè (ảnh nét đo được σ ≈ 0.6–0.8)
NGUONG_RUNG = 0.4      # tỉ số năng lượng gradient hướng yếu / hướng mạnh < ngưỡng -> rung tay
#                        (dòng chữ nét: ~0.7; rung 9 px: ~0.2; rung 15 px: ~0.1)
# Hiệu chỉnh: σ ước lượng thấp hơn σ thật (đo trên ảnh làm nhoè σ = 1, 2, 3 cho trung vị 1.08, 1.65, 2.27)
HIEU_CHINH = (1.7, 0.5)   # σ_psf = 1.7 x (σ_ước_lượng − 0.5)


def uoc_luong_sigma(xam):
    """σ nhoè Gaussian ước lượng (px) bằng tỉ số gradient khi làm mờ lại. None nếu ảnh quá ít biên."""
    f = xam.astype(np.float32)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    g1 = cv2.magnitude(gx, gy)
    m = cv2.GaussianBlur(f, (0, 0), SIGMA0)
    g2 = cv2.magnitude(cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3))
    v = np.median(xam)
    bien = cv2.Canny(xam, int(max(10, 0.33 * v * 0.5)), int(max(30, 0.66 * v * 0.5))) > 0
    bien &= g1 > np.percentile(g1, 90)  # chỉ lấy biên mạnh
    if bien.sum() < 30:
        return None
    R = g1[bien] / np.maximum(g2[bien], 1e-3)
    R = R[R > 1.01]
    if len(R) < 20:
        return None
    s = SIGMA0 / np.sqrt(R ** 2 - 1)
    return float(np.median(s))


def huong_rung(xam):
    """-> (góc rung độ, tỉ số yếu/mạnh). Góc 0 = rung ngang. Dùng tensor cấu trúc (tổng gx², gy², gx·gy)."""
    f = xam.astype(np.float32)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    a, b, c = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    tr, det = a + b, a * b - c * c
    l1 = tr / 2 + np.sqrt(max(tr * tr / 4 - det, 0))
    l2 = tr / 2 - np.sqrt(max(tr * tr / 4 - det, 0))
    # vector riêng ứng với trị riêng NHỎ = hướng gradient yếu = hướng rung
    goc = 0.5 * np.degrees(np.arctan2(2 * c, a - b)) + 90.0
    return goc % 180.0, (l2 / l1 if l1 > 0 else 1.0)


def do_dai_rung(xam, goc):
    """Độ dài vệt rung (px) bằng cepstrum theo hướng `goc`. None nếu không thấy rõ."""
    f = xam.astype(np.float32)
    h, w = f.shape
    f = f - f.mean()
    f *= np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)  # cửa sổ: bớt vạch giả ở mép
    pho = np.abs(np.fft.fft2(f))
    cep = np.real(np.fft.ifft2(np.log(pho + 1e-3)))
    t = np.radians(goc)
    tot, L_tot = 0.0, None
    # độ dài tối đa theo ĐÚNG hướng rung: ảnh thấp (một dòng chữ cao 48 px) không đo được vệt dọc dài
    L_max = int(min(40, (abs(np.cos(t)) * w + abs(np.sin(t)) * h) / 3))
    for L in range(3, max(4, L_max)):
        x, y = int(round(L * np.cos(t))) % w, int(round(L * np.sin(t))) % h
        v = cep[y, x]
        if v < tot:
            tot, L_tot = v, L
    return L_tot


def psf_gauss(sigma, co):
    k = cv2.getGaussianKernel(co, sigma)
    return (k @ k.T).astype(np.float32)


def psf_rung(L, goc, co):
    p = np.zeros((co, co), np.float32)
    c = co // 2
    dx, dy = (L - 1) / 2 * np.cos(np.radians(goc)), (L - 1) / 2 * np.sin(np.radians(goc))
    cv2.line(p, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    return p / max(p.sum(), 1e-6)


def wiener(kenh, psf, K=0.01):
    """Lọc Wiener một kênh ảnh (float 0..255). Đệm phản chiếu để bớt vân ở mép."""
    h, w = kenh.shape
    d = psf.shape[0]
    a = cv2.copyMakeBorder(kenh, d, d, d, d, cv2.BORDER_REFLECT)
    H = np.fft.fft2(psf, s=a.shape)
    H = H * np.exp(2j * np.pi * (np.fft.fftfreq(a.shape[0])[:, None] * (d // 2) + np.fft.fftfreq(a.shape[1])[None, :] * (d // 2)))
    G = np.fft.fft2(a)
    F = np.conj(H) / (np.abs(H) ** 2 + K) * G
    r = np.real(np.fft.ifft2(F))[d:d + h, d:d + w]
    return np.clip(r, 0, 255)


def danh_gia_nhoe(anh_bgr):
    """-> dict: nhoe (bool), kieu ('net' | 'gauss' | 'rung'), sigma, goc, ti_le_huong, L."""
    xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr
    s = uoc_luong_sigma(xam)
    goc, tl = huong_rung(xam)
    tt = {"sigma": None if s is None else round(s, 2), "goc": round(goc, 1), "ti_le_huong": round(tl, 2), "L": None}
    if tl < NGUONG_RUNG:
        L = do_dai_rung(xam, goc)
        if L and 4 <= L <= 40:
            tt.update(nhoe=True, kieu="rung", L=int(L))
            return tt
    if s is not None and s >= NGUONG_NHOE:
        tt.update(nhoe=True, kieu="gauss")
        return tt
    tt.update(nhoe=False, kieu="net")
    return tt


def khu_nhoe(anh_bgr, K=None):
    """-> (ảnh đã khử nhoè, thông tin). Ảnh nét trả về nguyên vẹn."""
    tt = danh_gia_nhoe(anh_bgr)
    if not tt["nhoe"]:
        return anh_bgr, tt
    if tt["kieu"] == "gauss":
        s = float(np.clip(HIEU_CHINH[0] * (tt["sigma"] - HIEU_CHINH[1]), 0.6, 4.0))
        tt["sigma_psf"] = round(s, 2)
        co = int(2 * np.ceil(3 * s) + 1)
        psf = psf_gauss(s, co)
        K = 0.003 if K is None else K
    else:
        co = int(tt["L"]) + 2 + (int(tt["L"]) + 1) % 2
        psf = psf_rung(int(tt["L"]), tt["goc"], co)
        K = 0.005 if K is None else K
    f = anh_bgr.astype(np.float32)
    ra = np.dstack([wiener(f[:, :, k], psf, K) for k in range(3)]) if f.ndim == 3 else wiener(f, psf, K)
    ra = ra.astype(np.uint8)
    # KIỂM TRA AN TOÀN: ước lượng sai hàm nhoè -> Wiener sinh vân, ảnh nát thành mảng đen. So lượng "mực"
    # (điểm tối sau Otsu) trước / sau; tăng quá 2 lần thì bỏ kết quả khử nhoè, giữ ảnh gốc.
    def muc(a):
        x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
        return float((cv2.threshold(x, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).mean())
    tt["muc_truoc"], tt["muc_sau"] = round(muc(anh_bgr), 3), round(muc(ra), 3)
    if tt["muc_sau"] > 2.0 * max(tt["muc_truoc"], 0.01):
        tt.update(nhoe=False, kieu=tt["kieu"] + "_bo_qua")
        return anh_bgr, tt
    return ra, tt
