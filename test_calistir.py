"""Bütün senaryoları farklı rastgele gürültülerle çalıştırır. Kullanım: python test_calistir.py [tekrar]"""
import sys
import numpy as np
from simulasyon import SENARYOLAR, calistir, olcut

tekrar = int(sys.argv[1]) if len(sys.argv) > 1 else 20
kalan = 0
print(f"{'Senaryo':<40}{'Geçti':>8}{'Ort.sapma':>11}{'Max sapma':>11}{'Çizgi payı':>12}  Durumlar")
for sen in SENARYOLAR:
    m = [olcut(calistir(sen, t)) for t in range(tekrar)]
    ok = [x["sonuc"] == sen.beklenen and x["tasma"] <= 0 and (sen.arama_olabilir or "ARAMA" not in x["durumlar"]) for x in m]
    kalan += tekrar - sum(ok)
    print(f"{sen.ad:<40}{sum(ok):>5}/{tekrar}{np.mean([x['ortalama'] for x in m]):>9.2f} m{max(x['en_buyuk'] for x in m):>9.2f} m"
          f"{-max(x['tasma'] for x in m):>10.2f} m  {','.join(sorted(set(sum((x['durumlar'] for x in m), []))))}"
          + ("" if all(ok) else "   <-- " + str([(i, x['sonuc']) for i, x in enumerate(m) if not ok[i]][:4])))
print("\nHEPSİ GEÇTİ" if not kalan else f"\n{kalan} deneme başarısız")
sys.exit(bool(kalan))
