"""Tek parkurda her şeyi gösteren resim ve animasyon üretir: parkur.png, parkur.gif"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
from simulasyon import Senaryo, calistir, olcut, YAY, R6, UZUN, EN, ARKA

RENK = {"TAKIP": "#2E8B6F", "KAYIP": "#E0A100", "KAVSAK": "#2F6FC4", "ARAMA": "#D2603A", "HATA": "#B3261E"}
AD = {"TAKIP": "Şerit takibi", "KAYIP": "Çizgi kayıp, son yolu izliyor", "KAVSAK": "Kavşağı geçiyor",
      "ARAMA": "Durdu, yavaşça arıyor", "HATA": "Tamamen durdu"}
sen = Senaryo("Parkur", [(25, 0), (20, 1 / 15), (20, 0), (YAY, -R6), (30, 0), (15, -1 / 12), (60, 0)],
              sol_yok=[(20, 35), (65, 65 + YAY), (130, 141)], sag_yok=[(65, 65 + YAY), (130, 141)], levhalar=[(65, "sag")])
k = calistir(sen, 3)
print(olcut(k))


def zemin(ax):
    for (p, var) in k["cizgiler"]:
        ax.plot(np.where(var, p[:, 0], np.nan), np.where(var, p[:, 1], np.nan), color="#33415C", lw=2)
    ax.set_aspect("equal")
    ax.axis("off")
    q = k["yol"].p[650] - 3.2 * k["yol"].n[650]
    ax.plot(*q, marker="s", ms=9, color="#2F6FC4")
    ax.annotate("sağa dön levhası", q, xytext=(8, -4), textcoords="offset points", fontsize=8, color="#2F6FC4")


d = np.array(k["durum"])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 9), height_ratios=[3, 1])
zemin(a1)
for ad, r in RENK.items():
    if (d == ad).any():
        a1.scatter(*k["xy"][d == ad].T, s=9, color=r, label=AD[ad], zorder=3)
a1.legend(frameon=False, fontsize=9, loc="best")
a1.set_title("Aracın izlediği yol", loc="left", fontweight="bold")
a2.axhspan(-1.15, 1.15, color="#EAF4F0")
a2.plot(k["t"], k["sapma"], color="#2E8B6F")
a2.set(xlabel="Süre (sn)", ylabel="Ortadan sapma (m)", ylim=(-1.4, 1.4))
a2.text(0.3, 1.2, "yeşil bant: düz yolda çizgiye değmeden kayabileceği pay", fontsize=8, color="#56657A")
a2.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("parkur.png", dpi=140)

fig, ax = plt.subplots(figsize=(7, 5.4))
zemin(ax)
iz, = ax.plot([], [], color="#2E8B6F", lw=1.5)
nok = ax.scatter([], [], s=7, color="#E0A100", zorder=4)
hed, = ax.plot([], [], "o", color="#B3261E", ms=5, zorder=5)
arac = ax.add_patch(Polygon(np.zeros((4, 2)), color="#2E8B6F", zorder=6))
yazi = ax.set_title("", loc="left", fontsize=11, fontweight="bold")


def kare(i):
    c, s = np.cos(k["aci"][i]), np.sin(k["aci"][i])
    R, m = np.array([[c, -s], [s, c]]), k["xy"][i]
    don = lambda q: np.asarray(q) @ R.T + m
    arac.set_xy(don([(-ARKA, EN / 2), (UZUN - ARKA, EN / 2), (UZUN - ARKA, -EN / 2), (-ARKA, -EN / 2)]))
    arac.set_color(RENK[d[i]])
    iz.set_data(*k["xy"][:i + 1].T)
    g = k["gorulen"][i]
    nok.set_offsets(don(np.vstack(g)) if g else np.empty((0, 2)))
    hed.set_data(*([z] for z in don(k["hedef"][i]))) if k["hedef"][i] else hed.set_data([], [])
    ax.set_xlim(m[0] - 16, m[0] + 16)
    ax.set_ylim(m[1] - 12, m[1] + 12)
    yazi.set_text(f"{AD[d[i]]}   {k['v'][i] * 3.6:.0f} km/s" + ("   sinyal: sağ" if k["sinyal"][i] == "sag" else ""))


FuncAnimation(fig, kare, frames=range(0, len(d), 4)).save("parkur.gif", writer=PillowWriter(fps=10), dpi=80)
