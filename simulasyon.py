"""2B simülasyon: yol, araç ve kamera yerine geçen gürültülü çizgi algılayıcı.

Kamera görüntüsü üretmez. YOLO + derinlik adımının çıktısını (çizgi noktaları) taklit eder.
"""
from dataclasses import dataclass, field, fields, replace
import numpy as np
from serit_takip import Ayar, Olcum, SeritTakip, HATA

DS = 0.1
KAMERA_X = 1.5            # arka akstan ileri, m
GORUS_MIN, GORUS_MAX = 3.0, 12.0
UZUN, EN, ARKA = 3.5, 1.2, 0.65   # araç boyu, eni, arka aksın gerisinde kalan kısım


@dataclass
class Senaryo:
    ad: str
    parcalar: list                          # (uzunluk m, eğrilik 1/m), sola +
    beklenen: str = "bitir"                 # "bitir" | "dur"
    genislik: float = 3.5
    sol_yok: list = field(default_factory=list)   # [(s0, s1)] çizginin olmadığı aralıklar
    sag_yok: list = field(default_factory=list)
    levhalar: list = field(default_factory=list)  # [(s, tip)]
    bozuk: list = field(default_factory=list)     # [(t0, t1)] görüntü bozuk
    engel: tuple | None = None                    # (t0, t1) önü dolu
    komsu_cizgi: bool = False                     # sağ komşu şeridin çizgisi de görünür
    baslangic: tuple = (0.0, 0.0)                 # yanal sapma m, açı rad
    gurultu: float = 0.03
    sure: float = 90.0
    sol_kesik: bool = False                       # sol çizgi kesik (iki yönlü yol)
    ek_cizgiler: list = field(default_factory=list)   # [(yanal m, s0, s1, "duz" | "kesik")]
    bariyerler: list = field(default_factory=list)    # [(yanal m, s0, s1)] LiDAR'ın gördüğü duvarlar
    tip_ver: bool = True                          # algılama düz/kesik bilgisini veriyor mu
    olc_s: float = 0.0                            # çizgiye değme bu noktadan sonra ölçülür
    arama_olabilir: bool = False                  # araç durup arama yapabilir mi


class Yol:
    def __init__(self, sen):
        k = np.concatenate([np.full(int(round(L / DS)), e) for L, e in sen.parcalar])
        self.aci = np.concatenate([[0], np.cumsum(k * DS)])
        orta = self.aci[:-1] + k * DS / 2
        self.p = np.vstack([[0, 0], np.cumsum(np.column_stack([np.cos(orta), np.sin(orta)]) * DS, 0)])
        self.s = np.arange(len(self.p)) * DS
        self.n = np.column_stack([-np.sin(self.aci), np.cos(self.aci)])

    def cizgi(self, yanal, yok):
        var = np.ones(len(self.s), bool)
        for a, b in yok:
            var &= ~((self.s >= a) & (self.s < b))
        return self.p + yanal * self.n, var

    def konum(self, q, i0):
        """q'nun yoldaki yeri: önceki indekse yakın ara, (indeks, yanal sapma)."""
        a, b = max(0, i0 - 60), min(len(self.p), i0 + 60)
        i = a + int(np.argmin(((self.p[a:b] - q) ** 2).sum(1)))
        return i, float((q - self.p[i]) @ self.n[i])


def calistir(sen, tohum=0, ayar=None, dt=0.05):
    rng = np.random.default_rng(tohum)
    yol, a = Yol(sen), SeritTakip(ayar)
    W = sen.genislik
    cizgiler = [yol.cizgi(W / 2, sen.sol_yok), yol.cizgi(-W / 2, sen.sag_yok)]
    if sen.sol_kesik:
        cizgiler[0] = (cizgiler[0][0], cizgiler[0][1] & (yol.s % 3.0 < 1.5))
    tipler = ["kesik" if sen.sol_kesik else "duz", "duz"]
    for yanal, s0, s1, tip in sen.ek_cizgiler:
        p, var = yol.cizgi(yanal, [])
        var = var & (yol.s >= s0) & (yol.s < s1) & ((yol.s % 3.0 < 1.5) if tip == "kesik" else True)
        cizgiler.append((p, var))
        tipler.append(tip)
    duvar = [yol.cizgi(y, [])[0][(yol.s >= a) & (yol.s < b)] for y, a, b in sen.bariyerler]
    for (y1, a1, b1), (y2, a2, b2) in zip(sen.bariyerler, sen.bariyerler[1:]):
        if b1 == a2:                              # uç uca duvarların arasını kapat (cebin yanları)
            i = min(int(b1 / DS), len(yol.p) - 1)
            duvar.append(yol.p[i] + np.linspace(y1, y2, 30)[:, None] * yol.n[i])
    duvar = np.vstack(duvar) if duvar else np.empty((0, 2))
    if sen.komsu_cizgi:
        tipler.append("duz")
        cizgiler.append(yol.cizgi(-1.5 * W, []))
    xy = yol.p[20] + sen.baslangic[0] * yol.n[20]
    aci, v, delta, idx, w = yol.aci[20] + sen.baslangic[1], 0.0, 0.0, 20, 0.0
    kayit = dict(t=[], xy=[], aci=[], v=[], delta=[], sapma=[], tasma=[], durum=[], s=[], hedef=[], gorulen=[], sinyal=[])
    sonuc = "sure_doldu"
    for adim in range(int(sen.sure / dt)):
        t = adim * dt
        R = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]])
        saglikli = not any(p <= t < q for p, q in sen.bozuk)
        # --- algılayıcı
        gorulen, gorulen_tip = [], []
        for (nokta, var), tip in zip(cizgiler, tipler):
            i0, i1 = max(0, idx - 20), min(len(nokta), idx + 200)
            loc = (nokta[i0:i1:2] - xy) @ R
            g = var[i0:i1:2] & (loc[:, 0] > GORUS_MIN) & (loc[:, 0] < GORUS_MAX)
            g &= np.abs(loc[:, 1]) < np.tan(np.radians(60)) * (loc[:, 0] - KAMERA_X)
            if g.sum() >= 3 and rng.random() > 0.05:          # %5 karede çizgi kaçar
                q = loc[g] + rng.normal(0, sen.gurultu, (g.sum(), 2)) + [0, rng.normal(0, sen.gurultu)]
                gorulen.append(q)
                gorulen_tip.append(tip)
        dl = (duvar - xy) @ R
        levha = None
        for s, tip in sen.levhalar:
            d = s - yol.s[idx]
            if 2 < d < 15 and rng.random() > 0.1:
                levha = (tip, d + rng.normal(0, 0.3))
        on_bos = not (sen.engel and sen.engel[0] <= t < sen.engel[1])
        o = dict(dt=dt, hiz=v * (1 + rng.normal(0.01, 0.01)), donme_hizi=w + rng.normal(0.002, 0.005),
                 goruntu_saglikli=saglikli, cizgiler=gorulen if saglikli else [],
                 levha=levha if saglikli else None, on_bos=on_bos,
                 cizgi_tipleri=gorulen_tip if saglikli and sen.tip_ver else None,
                 engeller=dl[(np.abs(dl) < 15).all(1)] if len(dl) else None)
        o = Olcum(**{f.name: o[f.name] for f in fields(Olcum) if f.name in o})
        k = a.adim(o)
        # --- kayıt
        merkez = xy + R @ [UZUN / 2 - ARKA, 0]
        idx, _ = yol.konum(xy, idx)
        _, sap = yol.konum(merkez, idx)
        kose = [yol.konum(xy + R @ [x, y], idx) for x in (-ARKA, UZUN - ARKA) for y in (EN / 2, -EN / 2)]
        cizgide = any(var[idx] for _, var in cizgiler[:2])
        kayit["tasma"].append(max(abs(y) for _, y in kose) - W / 2 if cizgide else np.nan)
        for ad, deger in dict(t=t, xy=xy.copy(), aci=aci, v=v, delta=delta, sapma=sap, durum=k.durum,
                              s=yol.s[idx], hedef=k.hedef, gorulen=gorulen if saglikli else [], sinyal=k.sinyal).items():
            kayit[ad].append(deger)
        if yol.s[idx] > yol.s[-1] - 14:
            sonuc = "bitir"
            break
        if ((dl[:, 0] > -ARKA) & (dl[:, 0] < UZUN - ARKA) & (np.abs(dl[:, 1]) < EN / 2)).any():
            sonuc = "carpti"
            break
        if k.durum == HATA and v < 0.02:
            sonuc = "dur"
            break
        # --- araç: hız ve direksiyon gecikmeli, kinematik bisiklet modeli
        v = max(0.0, v + float(np.clip(k.hiz - v, -2.5 * dt, 1.0 * dt)))
        delta += (k.direksiyon - delta) * dt / (0.15 + dt)
        w = v / a.a.dingil * np.tan(delta)
        xy = xy + v * dt * np.array([np.cos(aci + w * dt / 2), np.sin(aci + w * dt / 2)])
        aci += w * dt
    kayit = {k: (np.array(x) if k not in ("hedef", "gorulen", "durum", "sinyal") else x) for k, x in kayit.items()}
    kayit.update(sonuc=sonuc, yol=yol, cizgiler=cizgiler, sen=sen)
    return kayit


def olcut(k):
    ilk = k["s"] > 12 if k["sen"].baslangic != (0.0, 0.0) else k["s"] >= 0   # yana kaymış başlangıcı sayma
    return dict(sonuc=k["sonuc"], en_buyuk=float(np.max(np.abs(k["sapma"][ilk]))) if ilk.any() else 0.0,
                ortalama=float(np.mean(np.abs(k["sapma"][ilk]))) if ilk.any() else 0.0,
                tasma=float(np.nanmax(np.where(k["s"] >= k["sen"].olc_s, k["tasma"], -9.0))), sure=float(k["t"][-1]), durumlar=sorted(set(k["durum"])))


YAY = 6 * np.pi / 2
R6 = 1 / 6


def iki_yonlu(ad, yaricap, tip="sol", cep=False, tip_ver=True, W=3.5):
    """Gazebo'daki pist gibi: karşı şerit, bariyerler ve istenirse dönüş çıkışında sağda cep."""
    L = yaricap * np.pi / 2
    c, son = 40 + L, 40 + L + 60
    ek = [(1.5 * W, 0, 40, "duz"), (1.5 * W, c, son, "duz")]
    sag = -W / 2 - 1.2
    if cep:
        ek.append((-1.5 * W, c, c + 14, "duz"))
        duvar = [(sag, 0, 40), (-1.5 * W - 0.8, c, c + 14), (sag, c + 14, son)]
    else:
        duvar = [(sag, 0, 40), (sag, c, son)]
    duvar += [(1.5 * W + 0.8, 0, 38), (1.5 * W + 0.8, c + 2, son)]
    return Senaryo(ad, [(40, 0), (L, (1 if tip == "sol" else -1) / yaricap), (60, 0)], sol_kesik=True,
                   sol_yok=[(40, c)], sag_yok=[(40, c)], levhalar=[(40, tip)], ek_cizgiler=ek, bariyerler=duvar,
                   tip_ver=tip_ver, olc_s=c + 25)


SENARYOLAR = [
    Senaryo("Düz yol, yamuk başlangıç", [(80, 0)], baslangic=(0.5, np.radians(5))),
    Senaryo("S viraj (15 m ve 10 m)", [(20, 0), (20, 1 / 15), (8, 0), (15, -1 / 10), (35, 0)]),
    Senaryo("Dar şerit (3 m)", [(20, 0), (25, 1 / 15), (35, 0)], genislik=3.0),
    Senaryo("Virajda sol çizgi yok", [(20, 0), (25, 1 / 15), (35, 0)], sol_yok=[(15, 50)]),
    Senaryo("Sağ çizgi yok, komşu çizgi görünüyor", [(25, 0), (20, -1 / 15), (40, 0)], sag_yok=[(15, 55)], komsu_cizgi=True),
    Senaryo("İki çizgi 11 m yok, levha yok", [(80, 0)], sol_yok=[(30, 41)], sag_yok=[(30, 41)], arama_olabilir=True),
    Senaryo("Kamera 1 sn bozuk (virajda)", [(20, 0), (25, 1 / 15), (35, 0)], bozuk=[(8, 9)]),
    Senaryo("Kavşak: sağa dön", [(40, 0), (YAY, -R6), (45, 0)], sol_yok=[(40, 40 + YAY)], sag_yok=[(40, 40 + YAY)], levhalar=[(40, "sag")]),
    Senaryo("Kavşak: sola dön", [(40, 0), (YAY, R6), (45, 0)], sol_yok=[(40, 40 + YAY)], sag_yok=[(40, 40 + YAY)], levhalar=[(40, "sol")]),
    Senaryo("Kavşak: düz geç (15 m)", [(100, 0)], sol_yok=[(40, 55)], sag_yok=[(40, 55)], levhalar=[(40, "duz")]),
    Senaryo("Çizgi bitti, levha yok", [(100, 0)], "dur", sol_yok=[(40, 100)], sag_yok=[(40, 100)], arama_olabilir=True),
    Senaryo("Aramada önü dolu, sonra açılıyor", [(80, 0)], sol_yok=[(30, 42)], sag_yok=[(30, 42)], engel=(0, 30), arama_olabilir=True),
    iki_yonlu("İki yönlü: sola dön", 6),
    iki_yonlu("İki yönlü: sola dön, geniş dönüş (8 m)", 8),
    iki_yonlu("İki yönlü: sola dön, çıkışta cep", 6, cep=True),
    iki_yonlu("İki yönlü: sola dön, dar (4.5 m), cep", 4.5, cep=True),
    iki_yonlu("İki yönlü: sağa dön, çıkışta cep", 6, "sag", cep=True),
    replace(iki_yonlu("İki yönlü: karşı şeritte başla", 6), baslangic=(3.5, 0.0)),
]
