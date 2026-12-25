"""Giải mã lại một dòng đọc sai thành PTHH bằng TỪ ĐIỂN CHẤT + ĐỊNH LUẬT BẢO TOÀN NGUYÊN TỐ (không AI).

Dùng khi chuỗi đọc ra không phải PTHH hợp lệ, ví dụ ảnh chụp sách:
    'COa(rtg) + HaO(l)mHaCO3(tIg)'   (chỉ số 2 đọc thành 'a', trạng thái (aq)/(g) đọc nát, mũi tên đọc thành 'm')
    -> 'CO2 + H2O → H2CO3'

Cách làm (quy hoạch động trên chuỗi đọc được):
  * mỗi đoạn của chuỗi được giải thích bằng: [hệ số] + một chất trong từ điển (cho phép sai vài ký tự theo
    bảng ký tự dễ nhầm: 2~a/s/z, 3~8, O~0, l~I/1, H~FI/II, ...), hoặc dấu '+' / '→', hoặc bỏ qua ký tự rác
    (ký hiệu trạng thái, nhãn a), b)...);
  * chọn cách giải thích có tổng chi phí nhỏ nhất;
  * nếu không đọc được mũi tên, thử đặt mũi tên vào từng chỗ giữa hai chất;
  * CHỈ NHẬN khi PTHH thu được cân bằng đúng với hệ số đã đọc (hoặc mọi chất khớp gần như tuyệt đối và có
    mũi tên thật) — dòng chữ tiếng Anh/Việt gần như không bao giờ thoả điều này, nên không khoanh nhầm.
"""
import re
from functools import lru_cache

# ký tự đọc được -> ký tự thật hay bị nhầm (chi phí thay thế thấp)
_NHAM = {
    "2": "aszonyZSqd", "3": "81JBsg", "4": "AahqH", "5": "Ss", "6": "bGg", "7": "1T", "8": "3BS", "9": "gq",
    "1": "lIi|tJ", "0": "OoQD",
    "O": "0oQDC5", "o": "0Oa", "l": "I1i|tL", "I": "l1i|J", "i": "Il1j[|!", "C": "cGO", "c": "Ce", "N": "MHn4I",
    "M": "Nm", "g": "q9y", "S": "5s8", "s": "S5", "K": "kX", "a": "oe", "e": "co", "r": "t",
    "u": "n", "F": "fE", "B": "8", "P": "p", "Z": "z2",  "n": "mhu4",  "(": "[{tlI", ")": "]}J1lI", "H": "N",
    "A": "4", "b": "6h", "d": "a", "f": "F", "t": "f", "h": "b", "U": "u",
}
_HAI_THANH_MOT = {"H": ("FI", "Fl", "II", "lI", "Il", "I1", "1I", "11", "fI", "ll"), "m": ("rn",), "N": ("IV",)}
_RE_CHEAP = set("()[]{}JItzlrgqaeyks1ÍiI|.,:;'`")


_BANG = {}


def _sub(a, b):
    k = (a, b)
    v = _BANG.get(k)
    if v is None:
        v = _BANG[k] = _sub0(a, b)
    return v


def _sub0(a, b):
    """chi phí đọc ra ký tự b trong khi ký tự thật là a."""
    if a == b:
        return 0.0
    if b in _NHAM.get(a, ""):
        return 0.3
    if a.lower() == b.lower():
        return 0.4
    return 1.0


def _ed_cac_diem_cuoi(f, s, k, them=3):
    """Khoảng cách sửa (có trọng số) giữa công thức f và s[k:j] cho mọi j -> dict j: chi phí."""
    return {k + j: v for j, v in _ed(f, s[k:k + len(f) + them])}


@lru_cache(maxsize=200000)
def _ed(f, s):
    k, them = 0, len(s) - len(f)
    n = len(f)
    m = min(len(s) - k, n + them)
    if m <= 0:
        return {}
    INF = 9.0
    tr = [0.0] + [INF] * m  # hàng 0: f rỗng khớp s[k:k] thôi
    for j in range(1, m + 1):
        tr[j] = j * 1.0
    for i in range(1, n + 1):
        moi = [i * 1.0] + [INF] * m
        a = f[i - 1]
        for j in range(1, m + 1):
            b = s[k + j - 1]
            v = min(tr[j - 1] + _sub(a, b), tr[j] + 1.0, moi[j - 1] + 1.0)
            if j >= 2:  # một ký tự thật đọc thành 2 ký tự (H -> FI)
                hai = s[k + j - 2:k + j]
                if hai in _HAI_THANH_MOT.get(a, ()):
                    v = min(v, tr[j - 2] + 0.3)
            moi[j] = v
        tr = moi
    return tuple((j, tr[j]) for j in range(1, m + 1))


class GiaiMa:
    def __init__(self, tu_dien, la_pthh, kiem_tra_can_bang, can_bang=None, hop_le=None, la_chuoi=None):
        self.tu = sorted({t for t in tu_dien if 1 <= len(t) <= 16})
        self.tu_set = set(self.tu)
        self.la_pthh = la_pthh
        self.kiem = kiem_tra_can_bang
        self.can_bang = can_bang
        self.la_chuoi = la_chuoi
        self.hop_le = hop_le or (lambda f: True)
        self.theo_dau = {}
        for t in self.tu:
            for ch in {t[0]} | set(_NHAM.get(t[0], "")) | ({"F", "I", "l", "f"} if t[0] == "H" else set()):
                self.theo_dau.setdefault(ch, []).append(t)
                if ch.isalpha():
                    self.theo_dau.setdefault(ch.swapcase(), []).append(t)

    def _quy_hoach(self, s, them_tu=()):
        n = len(s)
        INF = 1e9
        tot = [INF] * (n + 1)
        ve = [None] * (n + 1)
        tot[0] = 0.0
        tu_them = list(them_tu)
        for i in range(n):
            if tot[i] >= INF:
                continue
            c0 = tot[i]
            ch = s[i]
            # 1) dấu + / mũi tên
            if ch in "+>":
                if c0 < tot[i + 1]:
                    tot[i + 1], ve[i + 1] = c0, (i, "dau", ch)
            # 1b) ký tự hay bị đọc thay cho dấu '+' hoặc mũi tên ('m', 'I', 't', ...): dấu chưa rõ loại
            if ch in "mItfJATurn0E":
                if c0 + 0.3 < tot[i + 1]:
                    tot[i + 1], ve[i + 1] = c0 + 0.3, (i, "dau", "?")
            # 2) bỏ qua ký tự rác
            phi = 0.35 if ch in _RE_CHEAP or ch.islower() else 0.6
            if ch in "+>":
                phi = 0.8
            if c0 + phi < tot[i + 1]:
                tot[i + 1], ve[i + 1] = c0 + phi, (i, "bo", ch)
            # 3) [hệ số] + chất
            m = re.match(r"\d{1,2}", s[i:])
            cac_k = [(i, 1)]
            if ch == "b" and i + 1 < n and s[i + 1].isupper():
                cac_k.append((i + 1, 6))  # hệ số 6 đọc thành 'b'
            if ch in "Zz" and i + 1 < n and s[i + 1].isupper():
                cac_k.append((i + 1, 2))
            if m and not (len(m.group()) == 1 and m.group() == "1"):
                hs = int(m.group())
                if 2 <= hs <= 20:
                    cac_k.append((i + len(m.group()), hs))
            for k, hs in cac_k:
                if k >= n:
                    continue
                ung = [(t, 0.0) for t in self.theo_dau.get(s[k], [])] + [(t, 0.5) for t in tu_them if t and t[0] == s[k]]
                for f, phat in ung:
                    if s[k].islower() and not f[0].islower():
                        phat += 0.6  # công thức luôn bắt đầu bằng chữ HOA
                    for j, d in _ed_cac_diem_cuoi(f, s, k).items():
                        gioi = 0.34 * len(f) + 0.01 if len(f) >= 3 else (0.31 if len(f) == 2 else 0.0)
                        if d > gioi:
                            continue
                        cost = c0 + d + phat + (0.05 if hs > 1 else 0)
                        if cost < tot[j]:
                            tot[j], ve[j] = cost, (i, "chat", (hs, f, d))
        # truy vết
        ds, j = [], n
        while j > 0:
            i, loai, gt = ve[j]
            ds.append((loai, gt, s[i:j]))
            j = i
        return tot[n], ds[::-1]

    def giai(self, chuoi, he_so_tin=True):
        """-> (phương_trình, danh_sách_sửa) hoặc None."""
        if not chuoi:
            return None
        s = chuoi.replace("→", ">").replace("->", ">").replace("⟶", ">").replace("=", ">")
        s = re.sub(r"\s+", "", s)
        if len(s) < 4 or len(s) > 90:
            return None
        if sum(ch.isupper() or ch.isdigit() for ch in s) < 0.3 * len(s):
            return None  # chủ yếu là chữ thường: dòng văn bản, không phải PTHH
        # công thức hợp lệ có sẵn trong chuỗi cũng được dùng làm ứng viên (chất không có trong từ điển)
        them = set()
        for tok in re.split(r"[+>]", s):
            tok = re.sub(r"^\d+", "", tok)
            if 2 <= len(tok) <= 14 and re.fullmatch(r"(?:[A-Z][a-z]?\d*|\((?:[A-Z][a-z]?\d*)+\)\d*)+", tok) and self.hop_le(tok):
                them.add(tok)
        tong, ds = self._quy_hoach(s, them)
        self._vet = ds
        chat = []  # (hệ số, công thức, sai_số, có '+' trước, có '>' trước, số ký tự rác trước)
        dau, rac = None, 0
        for loai, gt, doan in ds:
            if loai == "dau":
                dau = gt
            elif loai == "bo":
                rac += 1
            else:
                hs, f, d = gt
                chat.append({"hs": hs, "f": f, "d": d, "dau": dau, "rac": rac, "doan": doan})
                dau, rac = None, 0
        if len(chat) < 2:
            return None
        so_ky_chat = sum(len(c["doan"]) for c in chat) + s.count("+") + s.count(">")
        if so_ky_chat < 0.35 * len(s):
            return None  # phần lớn chuỗi là chữ rác -> dòng văn bản
        # chuỗi phản ứng (S → SO2 → SO3 → H2SO4): >= 3 chất, giữa mọi chất là mũi tên / dấu chưa rõ, không có '+'
        if self.la_chuoi and len(chat) >= 3 and all(c["dau"] in (">", "?") for c in chat[1:]) \
                and sum(c["d"] for c in chat) <= 0.35 * len(chat) and all(c["f"] in self.tu_set for c in chat):
            ch = " → ".join((str(c["hs"]) if c["hs"] > 1 else "") + c["f"] for c in chat)
            if self.la_chuoi(ch)[0]:
                return ch, [(c["doan"], c["f"]) for c in chat if c["doan"] != c["f"]]
        tot = self._chon(chat, them)
        if tot is None and 3 <= len(chat) <= 7:
            for k, c in enumerate(chat):  # một "chất" rất ngắn có thể là rác (ký hiệu (s) đọc thành 3S...)
                if len(c["doan"]) <= 3:
                    con = chat[:k] + chat[k + 1:]
                    if k < len(chat) - 1 and con[k]["dau"] is None:
                        con[k] = dict(con[k], dau=c["dau"])
                    t = self._chon(con, them, chat_bo=True)
                    if t and (tot is None or t[0] > tot[0]):
                        tot = t
                        chat_dung = con
            if tot:
                chat = chat_dung
        if tot is None:
            return None
        sua = [(c["doan"], (str(c["hs"]) if c["hs"] > 1 else "") + c["f"]) for c in chat
               if re.sub(r"[^A-Za-z0-9()]", "", c["doan"]) != (str(c["hs"]) if c["hs"] > 1 else "") + c["f"]]
        return tot[1], sua

    def _chon(self, chat, them, chat_bo=False):
        co_mui = [k for k, c in enumerate(chat) if c["dau"] == ">"]
        if len(co_mui) > 1:
            return None
        vi_tri = co_mui or [k for k in range(1, len(chat)) if chat[k]["dau"] != "+"]
        mot_cho = len(vi_tri) == 1
        if not vi_tri:
            vi_tri = list(range(1, len(chat)))
        tot = None
        for k in vi_tri:
            trai = " + ".join((str(c["hs"]) if c["hs"] > 1 else "") + c["f"] for c in chat[:k])
            phai = " + ".join((str(c["hs"]) if c["hs"] > 1 else "") + c["f"] for c in chat[k:])
            pt = trai + " → " + phai
            ok, _ = self.la_pthh(pt)
            if not ok:
                continue
            cb = self.kiem(pt)
            hs_doc = any(c["hs"] > 1 for c in chat)
            sai = sum(c["d"] for c in chat)
            # mức tin: cân bằng đúng với hệ số đã đọc (có ít nhất một hệ số) là chắc chắn nhất
            if cb is True and (hs_doc or co_mui or sai <= 0.35 * len(chat)) and not (chat_bo and not hs_doc):
                diem = (2, -sai)
            elif (co_mui or mot_cho) and not chat_bo and sai <= 0.31 and len(chat) >= 3 and all(c["f"] in self.tu_set for c in chat) \
                    and (self.can_bang is None or self.can_bang(pt) is not None):
                diem = (1, -sai)  # chưa cân bằng như đã viết nhưng mọi chất khớp từ điển và cân bằng được
            else:
                continue
            if tot is None or diem > tot[0]:
                tot = (diem, pt)
        return tot


def _ed_toan_bo(f, s):
    """Khoảng cách sửa có trọng số giữa công thức đúng f và chuỗi đọc ra s (khớp trọn)."""
    if abs(len(s) - len(f)) > 3:
        return 9.0
    return dict(_ed(f, s)).get(len(s), 9.0)


class SuaTheoChat:
    """Sửa từng CHẤT của một PTHH đã tách được hai vế: chất không có trong từ điển được thay bằng chất trong từ điển
    gần nhất (theo bảng ký tự dễ nhầm). Chọn tổ hợp có tổng sai khác nhỏ nhất mà PTHH CÂN BẰNG ĐƯỢC."""

    def __init__(self, tu_dien, la_pthh, kiem_tra_can_bang, can_bang, hop_le):
        self.tu = sorted(set(tu_dien))
        self.la_pthh, self.kiem, self.can_bang, self.hop_le = la_pthh, kiem_tra_can_bang, can_bang, hop_le
        self.theo_dai = {}
        for t in self.tu:
            self.theo_dai.setdefault(len(t), []).append(t)

    @lru_cache(maxsize=20000)
    def ung_vien(self, c):
        """-> tuple (chi phí, chất trong từ điển), tối đa 4, chi phí <= ngưỡng theo độ dài."""
        if c in self.theo_dai.get(len(c), ()):
            return ((0.0, c),)
        return self.lan_can(c)[:4]

    @lru_cache(maxsize=20000)
    def lan_can(self, c):
        """Các chất trong từ điển gần c (không tính chính c), tối đa 4."""
        nguong = max(1.01, 0.34 * len(c) + 0.01)
        ra = []
        for L in range(max(1, len(c) - 2), len(c) + 3):
            for t in self.theo_dai.get(L, ()):
                d = _ed_toan_bo(t, c)
                if d <= nguong:
                    ra.append((d, t))
        ra = sorted(x for x in ra if x[1] != c)
        return tuple(ra[:8])

    def sua(self, ve):
        """ve = [[(hệ số, chất), ...], [...]] -> (pt mới, [(cũ, mới)]) hoặc None."""
        import itertools
        import math
        vt = [(v, j) for v in (0, 1) for j in range(len(ve[v]))]
        if len(vt) > 8:
            return None
        lua, can_sua = [], False
        for v, j in vt:
            hs, c = ve[v][j]
            if c in self.theo_dai.get(len(c), ()):
                uv = [(0.0, c, hs)]
                if hs > 1:  # '20Cl2' = 'ZnCl2' (chữ đầu đọc thành số) – chỉ được chọn nếu PTHH mới cân bằng được
                    uv += [(d + 0.1, t, 1) for d, t in self.ung_vien(str(hs) + c) if t != c]
                lua.append(tuple(uv[:4]))
                continue
            uv = [(d, t, hs) for d, t in self.ung_vien(c)]
            if hs > 1:  # hệ số có thể là chữ đầu bị đọc thành số: '4a3PO4' -> 'Na3PO4'
                uv += [(d + 0.1, t, 1) for d, t in self.ung_vien(str(hs) + c)]
            if self.hop_le(c) and not re.search(r"\d{3,}|[2-9]\d(?!\d)", c.replace("12", "").replace("11", "").replace("10", "")):
                uv = [(0.0, c, hs)] + [x for x in uv if x[1] != c]  # công thức hợp lệ (chỉ số hợp lý): được giữ nguyên
            if not uv:
                return None
            lua.append(tuple(sorted(uv)[:4]))
            can_sua = True
        if not can_sua:
            return None
        while math.prod(len(x) for x in lua) > 400:
            k = max(range(len(lua)), key=lambda i: len(lua[i]))
            lua[k] = lua[k][:-1]
        co_he_so = any(h > 1 for s in ve for h, _ in s)
        tot = []
        for tohop in itertools.product(*lua):
            moi = [list(ve[0]), list(ve[1])]
            for (v, j), (_, t, h) in zip(vt, tohop):
                moi[v][j] = (h, t)
            pt = " → ".join(" + ".join((str(h) if h > 1 else "") + c for h, c in s) for s in moi)
            if not self.la_pthh(pt)[0]:
                continue
            cb = self.kiem(pt)
            if cb is not True and self.can_bang(pt) is None:
                continue  # không cân bằng được -> không phải phản ứng có thật
            chi_phi = sum(x[0] for x in tohop)
            if cb is True:  # cân bằng đúng như đã viết: bằng chứng mạnh (nhất là khi có hệ số)
                chi_phi -= 1.1 if co_he_so else 0.2
            tot.append((chi_phi, pt, tohop))
        if not tot:
            return None
        tot.sort(key=lambda x: x[0])
        if len(tot) > 1 and tot[1][0] - tot[0][0] < 0.05 and tot[1][1] != tot[0][1]:
            return None  # hai phương án ngang nhau: không đủ căn cứ
        _, pt, tohop = tot[0]
        sua = [((str(ve[v][j][0]) if ve[v][j][0] > 1 else "") + ve[v][j][1], (str(h) if h > 1 else "") + t)
               for (v, j), (_, t, h) in zip(vt, tohop) if (t, h) != (ve[v][j][1], ve[v][j][0])]
        return (pt, sua) if sua else None


    def sua_can_bang(self, ve):
        """PTHH đã viết HỆ SỐ nhưng chưa cân bằng: thử thay 1 (hoặc 2) chất bằng chất gần nó trong từ điển
        (thiếu / thừa một chỉ số: 'P' -> 'P4', '5O2' đọc thành 'SO2'...). Chỉ nhận khi PTHH mới CÂN BẰNG ĐÚNG
        với hệ số đã viết và là phương án duy nhất có ít thay đổi nhất."""
        import itertools
        vt = [(v, j) for v in (0, 1) for j in range(len(ve[v]))]
        if len(vt) > 7 or not any(h > 1 for s in ve for h, _ in s):
            return None
        lua = {}
        for v, j in vt:
            hs, c = ve[v][j]
            uv = [(d, t, hs) for d, t in self.lan_can(c) if d <= 1.01]
            # chữ cái đầu thật ra là hệ số: 'SO2' = 5 + O2, 'ZnO'... chỉ khi phần còn lại có trong từ điển
            so = {"S": 5, "s": 5, "Z": 2, "z": 2, "B": 8, "b": 6, "G": 6, "g": 9, "l": 1, "I": 1}.get(c[:1])
            if hs == 1 and so and so > 1 and c[1:] in self.theo_dai.get(len(c) - 1, ()):
                uv.append((0.3, c[1:], so))
            lua[(v, j)] = sorted(uv)[:6]
        dung = {}
        for k in (1, 2):
            for cho in itertools.combinations(vt, k):
                for tohop in itertools.product(*[lua[x] for x in cho]):
                    moi = [list(ve[0]), list(ve[1])]
                    for (v, j), (_, t, h) in zip(cho, tohop):
                        moi[v][j] = (h, t)
                    pt = " → ".join(" + ".join((str(h) if h > 1 else "") + c for h, c in s) for s in moi)
                    if self.la_pthh(pt)[0] and self.kiem(pt) is True:
                        sua = [((str(ve[v][j][0]) if ve[v][j][0] > 1 else "") + ve[v][j][1], (str(h) if h > 1 else "") + t)
                               for (v, j), (_, t, h) in zip(cho, tohop)]
                        dung.setdefault(pt, (sum(x[0] for x in tohop), sua))
            if dung:
                break
        if not dung:
            return None
        xep = sorted(dung.items(), key=lambda kv: kv[1][0])
        if len(xep) > 1 and xep[1][1][0] - xep[0][1][0] < 0.25:
            return None  # nhiều cách ngang nhau: không đủ căn cứ
        return xep[0][0], xep[0][1][1]
