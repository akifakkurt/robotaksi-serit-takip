"""Şerit takip algoritması (TAM v2 akış şeması).

Simülasyondan ve ROS'tan bağımsızdır: her karede bir Olcum alır, bir Komut döndürür.
Eksenler araca göredir: başlangıç arka aksın ortası, x ileri, y sol (metre).
"[TEST]" ve "[ARAC]" yazan değerler tahmindir, gerçek araçta ölçülüp ayarlanmalı.
"""
from dataclasses import dataclass, field
import numpy as np

TAKIP, KAYIP, KAVSAK, ARAMA, HATA = "TAKIP", "KAYIP", "KAVSAK", "ARAMA", "HATA"


@dataclass
class Ayar:
    dingil: float = 2.2               # [ARAC] m
    max_direksiyon: float = np.radians(30)       # [ARAC]
    direksiyon_hizi: float = np.radians(40)      # [TEST] rad/s, yumuşatma sınırı
    serit_genisligi: float = 3.5      # [ŞARTNAME] başlangıç tahmini, sürerken ölçülür
    max_hiz: float = 4.0              # [ŞARTNAME] m/s
    yavas_hiz: float = 1.5            # [TEST] çizgi kaybı ve kavşak
    arama_hizi: float = 0.7           # [TEST] yaklaşık 2.5 km/s
    yanal_ivme: float = 1.2           # [TEST] m/s2, virajda hızı belirler
    bakis_min: float = 3.0            # [TEST]
    bakis_max: float = 8.0            # [TEST]
    bakis_suresi: float = 1.5         # [TEST] bakış mesafesi = hız x süre
    cizgi_toleransi: float = 0.8      # [TEST] çizgi eski yerinden en fazla bu kadar kayabilir
    egri_hatasi: float = 0.35         # [TEST] m, noktalar eğriden bundan çok sapıyorsa çizgiye güvenme
    kayip_yavasla: float = 1.0        # m
    kayip_karar: float = 3.0          # m
    arama_siniri: float = 5.0         # m
    levha_yakin: float = 5.0          # m
    levha_kare: int = 3               # levha kaç kare üst üste görülmeli
    kavsak_yaricap: float = 6.0       # [ŞARTNAME] dönüş yarıçapı
    onay_kare: int = 3                # [TEST] kavşak çıkışında şerit kaç kare üst üste görülmeli
    supheli_kare: int = 20            # [TEST] beklenen kesik çizgi yoksa istenen kare sayısı
    gecis_kare: int = 5               # [TEST] yanlış şeritten doğru şeride geçmek için kare sayısı
    hizlanma: float = 0.5             # [TEST] m/s2, dönüşten sonra kademeli hızlanma
    on_uzunluk: float = 2.85          # [ARAC] arka akstan ön tampona, m
    arac_eni: float = 1.2             # [ARAC] m
    engel_payi: float = 0.15          # [TEST] m, aracın çevresinde bırakılan boşluk
    fren_ivmesi: float = 2.0          # [TEST] m/s2, durma mesafesi hesabı


@dataclass
class Olcum:
    dt: float
    hiz: float                        # m/s, RPM'den
    donme_hizi: float                 # rad/s, IMU'dan (sola +)
    goruntu_saglikli: bool = True
    cizgiler: list = field(default_factory=list)   # her biri Nx2 nokta (x, y)
    levha: tuple | None = None        # ("sag" | "sol" | "duz", kaç metre ileride)
    on_bos: bool = True               # LiDAR
    cizgi_tipleri: list | None = None      # cizgiler ile aynı sırada: "duz" | "kesik" | None
    engeller: np.ndarray | None = None     # LiDAR noktaları, Nx2 (x, y), araç eksenlerinde


@dataclass
class Komut:
    direksiyon: float                 # rad, sola +
    hiz: float                        # m/s
    durum: str
    sinyal: str | None = None
    hedef: tuple | None = None
    engel: bool = False               # yolun üstünde engel var, bu yüzden hız 0


def yanal_uzaklik(noktalar, yol):
    """Noktaların yola işaretli uzaklığı (yolun solu +)."""
    fark = noktalar[:, None, :] - yol[None, :, :]
    i = np.argmin((fark ** 2).sum(2), axis=1)
    t = np.gradient(yol, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    d = fark[np.arange(len(noktalar)), i]
    return t[i, 0] * d[:, 1] - t[i, 1] * d[:, 0]


class SeritTakip:
    def __init__(self, ayar=None):
        self.a = ayar or Ayar()
        self.genislik = self.a.serit_genisligi
        self.durum = TAKIP
        self.yol = None               # son bilinen şerit ortası, araç eksenlerinde
        self.egrilik = 0.0
        self.kayip = 0.0              # çizgisiz gidilen mesafe
        self.arama = 0.0
        self.durdu = False
        self.direksiyon = 0.0
        self.levha = None             # [tip, kalan mesafe]
        self._levha_sayac = (None, 0)
        self.donulen = 0.0
        self.kavsak_tip = None
        self.kavsak_yolu = 0.0
        self.iki_yonlu = False        # solu kesik, sağı düz çizgili yolda mıyız
        self.hiz_siniri = None        # dönüşten sonra kademeli hızlanma sınırı
        self._oturma = [0.0, 0.0]     # dönüşten sonra gidilen, düzgün gidilen mesafe
        self._onay = self._gecis = 0
        self._cift_goruldu = False

    # --- ana döngü -------------------------------------------------------
    def adim(self, o: Olcum) -> Komut:
        self._hareketi_isle(o)
        if self.durum == HATA:
            return self._komut(o, 0.0)
        if o.goruntu_saglikli:
            self._levhayi_isle(o)
        orta = self._seridi_bul(o) if o.goruntu_saglikli else None

        if orta is not None:
            if self.durum == KAVSAK:
                self.levha = None
                self._yavas_basla()
            self.yol, self.durum = orta, TAKIP
            self.kayip = self.arama = 0.0
            self.durdu = False
            return self._komut(o, self._kademeli(o, self._viraj_hizi()))

        self.kayip += o.hiz * o.dt
        if self.durum == KAVSAK:
            return self._kavsak(o)
        if self.durum == ARAMA:
            return self._ara(o)
        self.durum = KAYIP
        if self.yol is None:          # hiç şerit görülmedi: kör gitme
            return self._komut(o, 0.0)
        if self.kayip < self.a.kayip_yavasla:
            return self._komut(o, min(self._viraj_hizi(), self.hiz_siniri or np.inf))
        if self.kayip < self.a.kayip_karar:
            return self._komut(o, self.a.yavas_hiz)
        if self._kavsaga_girilebilir(o):
            self._kavsaga_gir()
            return self._kavsak(o)
        self.durum = ARAMA
        return self._ara(o)

    # --- hafıza ----------------------------------------------------------
    def _hareketi_isle(self, o):
        """Araç ilerledikçe hafızadaki yolu ve levha mesafesini kaydır."""
        ds, da = o.hiz * o.dt, o.donme_hizi * o.dt
        if self.yol is not None:
            c, s = np.cos(da), np.sin(da)
            p = self.yol - [ds, 0.0]
            self.yol = np.column_stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]])
        if self.levha:
            self.levha[1] -= ds
            if self.levha[1] < -3 * self.a.levha_yakin:   # geride kaldı
                self.levha = None
        if self.durum == KAVSAK:
            self.donulen += da
            self.kavsak_yolu += ds
        if self.durum == ARAMA:
            self.arama += ds if self.durdu else 0.0

    def _levhayi_isle(self, o):
        tip = o.levha[0] if o.levha else None
        onceki, n = self._levha_sayac
        n = n + 1 if tip and tip == onceki else (1 if tip else 0)
        self._levha_sayac = (tip, n)
        if n >= self.a.levha_kare and self.durum != KAVSAK:
            self.levha = [tip, float(o.levha[1])]

    # --- algı ------------------------------------------------------------
    def _seridi_bul(self, o):
        """Güvenilir çizgilerden şerit ortasını çıkar; yoksa None."""
        if self.durum == KAVSAK and abs(self.donulen) < 0.6 * abs(self._donus_acisi()):
            return None               # dönüş bitmeden görülen çizgiler başka yola ait
        adaylar = []
        tipler = o.cizgi_tipleri
        if tipler is None or len(tipler) != len(o.cizgiler):
            tipler = [None] * len(o.cizgiler)
        for c, tip in zip(o.cizgiler, tipler):
            c = np.asarray(c, float)
            k, hata = None, self.a.egri_hatasi
            for menzil in (np.inf, 9.0, 7.0):      # viraj giriş/çıkışında tek eğri uymazsa yakına bak
                p = c[c[:, 0] < menzil]
                if len(p) < 6 or np.ptp(p[:, 0]) < 2.0:
                    break
                kk = np.polyfit(p[:, 0], p[:, 1], 2 if np.ptp(p[:, 0]) > 4 else 1)
                h = np.sqrt(np.mean((np.polyval(kk, p[:, 0]) - p[:, 1]) ** 2))
                if h < (0.7 * hata if k is not None else hata):   # kısaltmak ancak belirgin iyileştirirse
                    k, hata, x = kk, h, np.linspace(p[:, 0].min(), p[:, 0].max(), 15)
                if hata < 0.12:
                    break
            if k is None:
                continue
            if abs(np.polyval(np.polyder(k), x[0])) > 1.2:
                continue
            adaylar.append((k, x, np.column_stack([x, np.polyval(k, x)]), tip))
        cikis = self.durum in (KAVSAK, ARAMA)
        gecis = None if cikis else self._dogru_serit(adaylar)
        sol, sag = gecis or self._eslestir(adaylar)
        if sol is None and sag is None:
            self._onay = 0
            return None
        if cikis:                                  # tek kareye güvenme
            self._onay += 1
            supheli = self.iki_yonlu and not self._ideal(sol, sag)
            if self._onay < (self.a.supheli_kare if supheli else self.a.onay_kare):
                return None
        self._onay = 0
        self._cift_goruldu = sol is not None and sag is not None
        if self._cift_goruldu and sol[3] and sag[3]:
            self.iki_yonlu = self._ideal(sol, sag)

        if sol is not None and sag is not None:
            g = float(np.mean(yanal_uzaklik(sol[2], self._uzat(sag[2]))))
            if abs(g - self.genislik) < 0.2 * self.genislik:
                self.genislik += 0.1 * (g - self.genislik)
            elif self.yol is not None:             # çelişiyorlar: eski yerine yakın olan kalır
                hs, hg = (abs(np.mean(yanal_uzaklik(q[2], self._uzat(self.yol))) - i * self.genislik / 2)
                          for q, i in ((sol, 1), (sag, -1)))
                sol, sag = (sol, None) if hs < hg else (None, sag)
            else:
                return None

        ortalar = []
        for q, isaret in ((sol, -1), (sag, 1)):    # çizgiyi yarım şerit içeri kaydır
            if q is None:
                continue
            egim = np.polyval(np.polyder(q[0]), q[1])
            n = np.column_stack([-egim, np.ones_like(egim)]) / np.sqrt(1 + egim ** 2)[:, None]
            ortalar.append(q[2] + isaret * n * self.genislik / 2)
        p = np.vstack(ortalar)
        k = np.polyfit(p[:, 0], p[:, 1], 2 if np.ptp(p[:, 0]) > 4 else 1)
        x = np.linspace(0.0, p[:, 0].max(), 40)
        y = np.polyval(k, x)
        if self.yol is not None and not (cikis or gecis) and np.all(np.diff(self.yol[:, 0]) > 0):
            icinde = (x >= self.yol[0, 0]) & (x <= self.yol[-1, 0])
            eski = np.interp(x, self.yol[:, 0], self.yol[:, 1])
            fark = np.where(icinde, eski - y, 0.0)
            k = np.polyfit(x, y + 0.5 * fark, 2)   # önceki kareyle yumuşat
            y = np.polyval(k, x)
        d1, d2 = np.polyval(np.polyder(k), x), np.polyval(np.polyder(k, 2), x)
        self.egrilik = float(np.max(np.abs(d2) / (1 + d1 ** 2) ** 1.5))
        return np.column_stack([x, y])

    def _eslestir(self, adaylar):
        """Her çizginin sol mu sağ mı olduğunu hafızadaki yola göre seç."""
        if self.durum in (KAVSAK, ARAMA):          # çıkışta hafıza kaymış olabilir: çift çizgi yeter
            cift = self._cift_bul(adaylar)
            if cift:
                return cift
        en_iyi = {1: (None, np.inf), -1: (None, np.inf)}
        tol = self.a.cizgi_toleransi * (1.5 if self.durum in (KAVSAK, ARAMA) else 1.0)
        for q in adaylar:
            if self.yol is not None:
                yakin = q[2][q[1] < max(7.0, q[1][4])]        # uzaktaki eğri hatası kararı bozmasın
                u = yanal_uzaklik(yakin, self._uzat(self.yol))
                if np.std(u) > 0.8:
                    continue
                for i in (1, -1):
                    if self.iki_yonlu and self.durum in (KAVSAK, ARAMA) and q[3] == ("duz" if i == 1 else "kesik"):
                        continue                   # iki yönlü yolda sol çizgi kesik, sağ çizgi düzdür
                    h = abs(np.mean(u) - i * self.genislik / 2)
                    if h < tol and h < en_iyi[i][1]:
                        en_iyi[i] = (q, h)
            else:                                  # ilk kare: iki yandaki en yakın çizgi
                y = q[2][0, 1]
                i = 1 if y > 0 else -1
                if abs(y) < 0.9 * self.genislik and abs(y) < en_iyi[i][1]:
                    en_iyi[i] = (q, abs(y))
        return en_iyi[1][0], en_iyi[-1][0]

    @staticmethod
    def _ideal(sol, sag):
        """Sağdan akan iki yönlü yolda kendi şeridimiz: solu kesik, sağı düz."""
        return sol is not None and sag is not None and sol[3] == "kesik" and sag[3] == "duz"

    def _dogru_serit(self, adaylar):
        """Takip edilen şerit yanlışsa ve doğrusu birkaç karedir görünüyorsa doğrusunu döndür."""
        cift = self._cift_bul(adaylar) if self.yol is not None else None
        if not cift or not self._ideal(*cift):
            self._gecis = 0
            return None
        yol = self._uzat(self.yol)
        fark = sum(np.mean(yanal_uzaklik(q[2], yol)) for q in cift) / 2
        self._gecis = self._gecis + 1 if abs(fark) > self.genislik / 2 else 0
        if self._gecis < self.a.gecis_kare:
            return None
        self._gecis = 0
        self._yavas_basla()
        return cift

    def _cift_bul(self, adaylar):
        """Şerit genişliğinde, paralel iki çizgi. Önce solu kesik sağı düz olan, sonra beklenen yola en yakını."""
        iyi, en_iyi = None, (2, 0.0)
        sinir = 1.5 * self.a.cizgi_toleransi + self.genislik / 2
        yol = self._uzat(self.yol)
        for a in adaylar:
            for b in adaylar:
                if a is b or b[3] == "kesik":      # sağı kesik olan karşı ya da sol şerittir
                    continue
                g = yanal_uzaklik(a[2], self._uzat(b[2]))
                if abs(np.mean(g) - self.genislik) > 0.15 * self.genislik or np.std(g) > 0.4:
                    continue
                h = abs(np.mean(yanal_uzaklik(a[2], yol)) + np.mean(yanal_uzaklik(b[2], yol))) / 2
                ideal = self._ideal(a, b)
                puan = (0 if ideal else 1, h)
                if h < (1.5 * self.genislik if ideal else sinir) and puan < en_iyi:
                    iyi, en_iyi = (a, b), puan
        return iyi

    @staticmethod
    def _uzat(yol, metre=15.0):
        yon = yol[-1] - yol[-3]
        yon = yon / np.linalg.norm(yon)
        return np.vstack([yol, yol[-1] + yon * np.arange(0.3, metre, 0.3)[:, None]])

    # --- çizgi yokken ----------------------------------------------------
    def _kavsaga_girilebilir(self, o):
        return bool(o.goruntu_saglikli and self.levha and abs(self.levha[1]) <= self.a.levha_yakin)

    def _donus_acisi(self):
        return {"sag": -np.pi / 2, "sol": np.pi / 2, "duz": 0.0}[self.kavsak_tip]

    def _kavsaga_gir(self):
        """Levhanın yerine kadar düz, sonra yay, sonra düz bir yol çiz."""
        self.durum, self.kavsak_tip = KAVSAK, self.levha[0]
        self.donulen = self.kavsak_yolu = 0.0
        # hafızadaki şeride oturt: araçtan geçen değil, şerit ortasından geçen çizgi
        y = self._uzat(self.yol)
        i = int(np.argmin((y ** 2).sum(1)))
        bas = y[i]
        aci = np.arctan2(*(y[i + 2] - y[i])[::-1])
        on = max(self.levha[1], 0.0)
        R, don = self.a.kavsak_yaricap, self._donus_acisi()
        n = int(max(on, 0.3) / 0.3)
        p = [np.column_stack([np.linspace(0, on, n + 1), np.zeros(n + 1)])]
        if don:
            t = np.linspace(0, abs(don), 32)[1:]
            p.append(np.column_stack([on + R * np.sin(t), np.sign(don) * R * (1 - np.cos(t))]))
        son = p[-1][-1]
        yon = np.array([np.cos(don), np.sin(don)])
        p.append(son + yon * np.arange(0.3, 15, 0.3)[:, None])
        p = np.vstack(p)
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
        c, s = np.cos(aci), np.sin(aci)
        self.yol = p @ np.array([[c, s], [-s, c]]) + bas
        self.kavsak_sinir = on + R * abs(don) + self.a.kayip_karar + self.a.arama_siniri

    def _kavsak(self, o):
        if self.kavsak_yolu > self.kavsak_sinir:   # çıkışta çizgi bulunamadı
            self.durum, self.durdu, self.arama, self.levha = ARAMA, False, 0.0, None
            return self._ara(o)
        return self._komut(o, self.a.yavas_hiz)

    def _ara(self, o):
        if self.durdu and self._kavsaga_girilebilir(o):
            self._kavsaga_gir()
            return self._kavsak(o)
        if o.hiz < 0.05:
            self.durdu = True
        if not self.durdu or not o.on_bos or not o.goruntu_saglikli:
            return self._komut(o, 0.0)
        if self.arama >= self.a.arama_siniri:
            self.durum = HATA
            return self._komut(o, 0.0)
        return self._komut(o, self.a.arama_hizi)

    # --- kontrol ---------------------------------------------------------
    def _viraj_hizi(self):
        e = max(self.egrilik, abs(np.tan(self.direksiyon)) / self.a.dingil, 1e-3)   # yol ya da direksiyon
        return float(min(self.a.max_hiz, np.sqrt(self.a.yanal_ivme / e)))

    def _yavas_basla(self):
        self.hiz_siniri, self._oturma = self.a.yavas_hiz, [0.0, 0.0]

    def _kademeli(self, o, hiz):
        """Dönüşten sonra şeride oturana kadar yavaş git, sonra yavaş yavaş hızlan."""
        if self.hiz_siniri is None:
            return hiz
        ds = o.hiz * o.dt
        self._oturma[0] += ds
        if self._cift_goruldu and abs(self.direksiyon) < np.radians(8):
            self._oturma[1] += ds
        if self._oturma[1] > 3.0 or self._oturma[0] > 15.0:
            self.hiz_siniri += self.a.hizlanma * o.dt
        sinir = self.hiz_siniri
        if sinir >= self.a.max_hiz:
            self.hiz_siniri = None
        return min(hiz, sinir)

    def _engel_var(self, o):
        """Bu direksiyonla durma mesafesi içinde araç bir LiDAR noktasına değer mi?"""
        if o.engeller is None or len(o.engeller) == 0:
            return False
        p, a = np.asarray(o.engeller, float), self.a
        yari = a.arac_eni / 2
        govde = (p[:, 0] > a.on_uzunluk - 3.5) & (p[:, 0] < a.on_uzunluk) & (np.abs(p[:, 1]) < yari)
        p = p[~govde]                              # LiDAR'ın gördüğü kendi gövdemiz
        e = np.tan(self.direksiyon) / a.dingil
        for s in np.arange(0.0, o.hiz ** 2 / (2 * a.fren_ivmesi) + 0.6, 0.25):
            t = e * s
            x0, y0 = (s, 0.0) if abs(e) < 1e-6 else (np.sin(t) / e, (1 - np.cos(t)) / e)
            x = np.cos(t) * (p[:, 0] - x0) + np.sin(t) * (p[:, 1] - y0)
            y = -np.sin(t) * (p[:, 0] - x0) + np.cos(t) * (p[:, 1] - y0)
            if ((x > 0) & (x < a.on_uzunluk + a.engel_payi) & (np.abs(y) < yari + a.engel_payi)).any():
                return True
        return False

    def _komut(self, o, hiz):
        hedef = None
        if self.yol is not None and self.durum != HATA:
            bakis = float(np.clip(o.hiz * self.a.bakis_suresi, self.a.bakis_min, self.a.bakis_max))
            y = self._uzat(self.yol)
            r = np.hypot(y[:, 0], y[:, 1])
            ilk = int(np.argmin(r))
            j = ilk + int(np.argmax(r[ilk:] >= bakis)) if np.any(r[ilk:] >= bakis) else len(y) - 1
            hedef = y[j]
            aci = np.arctan2(hedef[1], hedef[0])
            istenen = np.arctan(2 * self.a.dingil * np.sin(aci) / r[j])   # Pure Pursuit
            istenen = np.clip(istenen, -self.a.max_direksiyon, self.a.max_direksiyon)
            sinir = self.a.direksiyon_hizi * o.dt
            self.direksiyon += float(np.clip(istenen - self.direksiyon, -sinir, sinir))
        sinyal = self.kavsak_tip if self.durum == KAVSAK and self.kavsak_tip != "duz" else None
        engel = self._engel_var(o)
        return Komut(self.direksiyon, 0.0 if engel else hiz, self.durum, sinyal,
                     None if hedef is None else tuple(hedef), engel)
