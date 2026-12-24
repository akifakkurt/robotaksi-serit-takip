# Robotaksi şerit takibi

Şeridin ortasını ileriye bakarak takip eden, çizgi kaybolunca yavaşlayıp arayan ve levhaya göre kavşaktan dönen bir algoritma ile 2B simülasyonu.

![Aracın parkurdaki sürüşü](parkur.gif)

> Yalnız basit bir 2B simülasyonda denendi, gerçek araçta denenmedi.

## Kurulum ve çalıştırma

```
pip install numpy matplotlib pillow
python -X utf8 test_calistir.py 5
```

## Dosyalar

- `serit_takip.py`: algoritma. ROS veya simülatör bilmez; `Olcum` alır, `Komut` döndürür. Ayarlar en üstte.
- `simulasyon.py`: yol, araç ve gürültülü çizgi algılayıcı.
- `test_calistir.py`: 12 senaryo. `py -3 -X utf8 test_calistir.py 20`
- `zorlama.py`: yanlış ayar ve aşırı gürültü denemeleri.
- `gorsel.py`: `parkur.png` ve `parkur.gif` üretir.

## Simülasyonun kapsamadığı şeyler
- Kamera görüntüsü ve YOLO yok, çizgi noktaları doğrudan veriliyor.
- Lastik kayması yok. Virajda yavaşlamanın faydası burada ölçülemez.
- LiDAR yalnız "önü boş/dolu" bilgisi. Şerit takibi sırasında engelde durma kodu yok.
- Dingil mesafesi, direksiyon sınırı, şerit genişliği ve kavşak yarıçapı tahmin.

## Bilinen zayıflıklar
- Kavşağın gerçek yarıçapı ayardan (6 m) farklıysa araç çıkışta çizgiyi geçebilir (bkz. `zorlama.txt`).
- Levhasız 14 m çizgi boşluğunda 5 m arama sınırı çoğu denemede yetmedi, araç durdu.
