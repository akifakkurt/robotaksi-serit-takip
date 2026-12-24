# Robotaksi şerit takibi

Şeridin ortasını ileriye bakarak takip eden, çizgi kaybolunca yavaşlayıp arayan ve levhaya göre kavşaktan dönen bir algoritma ile 2B simülasyonu.

![Aracın parkurdaki sürüşü](parkur.gif)

> Bu sürüm yalnız basit bir 2B simülasyonda denendi. Önceki sürüm Gazebo'da denendi ve kavşak çıkışında yanlış şeride girdi; düzeltmeler Gazebo'da henüz denenmedi. Gerçek araçta denenmedi.

## Kurulum ve çalıştırma

```
pip install numpy matplotlib pillow
python -X utf8 test_calistir.py 5
```

## Kendi simülasyonuna bağlama

Her karede bir `Olcum` doldurup `adim` çağır, dönen `Komut` içindeki direksiyonu ve hızı araca ver. Kavşak çıkışında doğru şeridi seçmesi için şu iki alanı da doldur:

- `cizgi_tipleri`: `cizgiler` ile aynı sırada `"duz"`, `"kesik"` ya da bilinmiyorsa `None`. Verilmezse araç cebi veya karşı şeridi kendi şeridi sanabilir.
- `engeller`: LiDAR noktaları, metre, araç eksenlerinde (başlangıç arka aks, x ileri, y sol). Verilmezse yol üstündeki bariyerde durmaz.

```python
o = Olcum(dt, hiz, donme_hizi, cizgiler=[sol, sag], cizgi_tipleri=["kesik", "duz"],
          levha=("sol", 8.0), engeller=lidar_xy)
k = algoritma.adim(o)      # k.direksiyon (rad, sola +), k.hiz (m/s), k.engel
```

`Ayar` içindeki `on_uzunluk`, `arac_eni`, `dingil` ve `kavsak_yaricap` değerlerini kendi aracına ve pistine göre değiştir.

## Dosyalar

- `serit_takip.py`: algoritma. ROS veya simülatör bilmez; `Olcum` alır, `Komut` döndürür. Ayarlar en üstte.
- `simulasyon.py`: yol, araç ve gürültülü çizgi algılayıcı.
- `test_calistir.py`: 18 senaryo. `py -3 -X utf8 test_calistir.py 20`
- `zorlama.py`: yanlış ayar ve aşırı gürültü denemeleri.
- `gorsel.py`: `parkur.png` ve `parkur.gif` üretir.

## Simülasyonun kapsamadığı şeyler
- Kamera görüntüsü ve YOLO yok, çizgi noktaları doğrudan veriliyor.
- Lastik kayması yok. Virajda yavaşlamanın faydası burada ölçülemez.
- LiDAR yalnız bariyer noktaları olarak var. Araç engelde durur, çevresinden dolaşmaz.
- Dingil mesafesi, direksiyon sınırı, şerit genişliği ve kavşak yarıçapı tahmin.

## Bilinen zayıflıklar
- Doğru şerit kuralı sağdan akan, solu kesik sağı düz çizgili iki yönlü yola göredir.
- Çok dar sola dönüşte (4 m) araç bariyere değmeden durup kalabiliyor (10 denemenin 7'si).
- Kavşağın gerçek yarıçapı ayardan (6 m) çok farklıysa ve çizgi tipi ayırt edilmiyorsa araç çıkışta çizgiyi geçebilir (bkz. `zorlama.txt`).
- Levhasız 14 m çizgi boşluğunda 5 m arama sınırı çoğu denemede yetmedi, araç durdu.
