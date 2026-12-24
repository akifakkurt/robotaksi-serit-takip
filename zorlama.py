"""Algoritmanın sınırlarını arar: yanlış ayar, fazla gürültü, kaçan levha, kapatılmış koruma."""
from copy import deepcopy
from multiprocessing import Pool
import numpy as np
from serit_takip import Ayar
from simulasyon import SENARYOLAR, Senaryo, calistir, iki_yonlu, olcut

S = {s.ad: s for s in SENARYOLAR}


def kavsak(r, tip="sag", levha=True, g=0.03):
    L, e = r * np.pi / 2, (-1 if tip == "sag" else 1) / r
    return Senaryo("", [(40, 0), (L, e), (45, 0)], "bitir", sol_yok=[(40, 40 + L)], sag_yok=[(40, 40 + L)],
                   levhalar=[(40, tip)] if levha else [], gurultu=g)


def degis(s, **k):
    s = deepcopy(s)
    for a, b in k.items():
        setattr(s, a, b)
    return s


sv, komsu = S["S viraj (15 m ve 10 m)"], S["Sağ çizgi yok, komşu çizgi görünüyor"]
DENEMELER = [
    ("S viraj, gürültü 10 cm", degis(sv, gurultu=0.10), {}),
    ("S viraj, gürültü 20 cm", degis(sv, gurultu=0.20), {}),
    ("S viraj, dingil %20 yanlış", sv, dict(dingil=1.76)),
    ("S viraj, yakına bak (1.5 m)", sv, dict(bakis_min=1.5, bakis_max=1.5)),
    ("S viraj, hep uzağa bak (8 m)", sv, dict(bakis_min=8.0)),
    ("S viraj, virajda yavaşlama yok", sv, dict(yanal_ivme=99.0)),
    ("Komşu çizgi, koruma kapalı", komsu, dict(cizgi_toleransi=9.0)),
    ("Kavşak gerçekte 5 m, ayar 6 m", kavsak(5), {}),
    ("Kavşak gerçekte 8 m, ayar 6 m", kavsak(8), {}),
    ("Kavşak gerçekte 10 m, ayar 6 m", kavsak(10), {}),
    ("Kavşak, levha kaçtı (durmalı)", degis(kavsak(6, levha=False), beklenen="dur"), {}),
    ("Kavşak, gürültü 10 cm", kavsak(6, g=0.10), {}),
    ("Çizgisiz 14 m, levha yok", degis(S["İki çizgi 11 m yok, levha yok"], sol_yok=[(30, 44)], sag_yok=[(30, 44)]), {}),
    ("Kamera 4 sn bozuk (virajda)", degis(S["Kamera 1 sn bozuk (virajda)"], bozuk=[(8, 12)]), {}),
] + [
    (f"İki yönlü {'cepli ' if cep else ''}{tip} {r} m{'' if tv else ', çizgi tipi yok'}", iki_yonlu("", r, tip, cep, tv), {})
    for tv in (True, False) for r in (4, 6, 8, 10) for tip, cep in (("sol", False), ("sol", True), ("sag", True))
]


def kos(a):
    i, t = a
    _, s, ay = DENEMELER[i]
    return i, olcut(calistir(s, t, Ayar(**ay)))


if __name__ == "__main__":
    N = 10
    with Pool() as p:
        r = p.map(kos, [(i, t) for i in range(len(DENEMELER)) for t in range(N)])
    for i, (ad, s, _) in enumerate(DENEMELER):
        m = [x for j, x in r if j == i]
        say = sum(x["sonuc"] == s.beklenen and x["tasma"] <= 0 for x in m)
        print(f"{ad:<42}{say:>3}/{N}  max sapma {max(x['en_buyuk'] for x in m):6.2f} m  çizgi payı {-max(x['tasma'] for x in m):6.2f} m  "
              f"{sorted(set(x['sonuc'] for x in m))}")
