# MorphoScan

> **Morfolojik İşlemler ve Perspektif Dönüşümü Tabanlı Akıllı Belge Tarama Sistemi**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B%20%7C%205.x-green?logo=opencv)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-orange?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-red)
![pytest](https://img.shields.io/badge/test-pytest-yellow?logo=pytest)
![Lisans](https://img.shields.io/badge/Lisans-MIT-lightgrey)

---

## Proje Özeti

MorphoScan, derin öğrenme veya OCR çerçevesi kullanmadan, yalnızca klasik dijital görüntü işleme teknikleriyle telefonla çekilmiş eğik, gölgeli belge fotoğraflarını bulur, perspektifini düzeltir ve tarayıcı çıktısına benzeyen düz, temiz bir görüntüye dönüştürür.

**Temel Sorun:** Akıllı telefonla çekilen belge fotoğraflarında şu üç sorun aynı anda ortaya çıkabilir:
1. Belge eğik veya perspektif bozukluğu içerebilir.
2. Yüzey ve kağıt benzer renkte olduğunda kenarlar soluk kalır.
3. El gölgeleri veya eşit olmayan aydınlatma okunabilirliği düşürür.

MorphoScan bu üç sorunu **Morfolojik Kapama**, **LAB renk uzayında aday dörtgen puanlama** ve **4-Nokta Perspektif Dönüşümü** ile klasik yöntemlerle çözer.

---

## Günlük Hayatta Hangi Problemi Çözüyor?

Kağıt hâlâ her yerde: market fişi, fatura, makbuz, bilet, dilekçe, el yazısı not. Bunları saklamak veya birine iletmek gerektiğinde çoğu kişi telefonla fotoğraf çeker. Ortaya çıkan görüntü ise eğik, gölgeli, arkasında masa veya el görünen ve okunması zor bir fotoğraftır.

| Durum | Sorun | MorphoScan ne yapar? |
|---|---|---|
| Masraf / harcama bildirimi | Muhasebe fişin okunaklı, düz bir kopyasını ister; masanın ve elin göründüğü eğik fotoğraf kabul edilmez. | Fişi bulur, düzleştirir ve yalnızca kağıdı içeren siyah-beyaz bir tarama üretir. |
| Garanti ve iade | Termal fişler birkaç ay içinde solar; fiş kaybolunca garanti hakkı da kaybolur. | Fiş solmadan önce kontrastı yüksek bir kopyası arşivlenir. |
| Resmi başvurular | Okul, kurum veya banka başvurularında belge "taranmış" olarak istenir, tarayıcı ise çoğu evde yoktur. | Telefon fotoğrafı tarayıcı çıktısına benzer bir sayfaya dönüştürülür. |
| Ders notu ve el yazısı | Tahta veya defter fotoğrafları gölgeli ve eğik çıkar, yazdırınca griye boğulur. | Gölge, kağıt arka planı kestirilerek silinir; yazı siyah, kağıt beyaz kalır. |
| Gizlilik | Kimlik bilgisi içeren belgeleri bulut tabanlı tarama uygulamalarına yüklemek istenmeyebilir. | Her şey yerel bilgisayarda, internet bağlantısı olmadan çalışır. |
| Zayıf donanım | Derin öğrenme modelleri GPU ve büyük model dosyaları ister. | Yalnızca OpenCV ve NumPy ile, sıradan bir bilgisayarda görüntü başına yaklaşık yarım saniyede çalışır. |

---

## Özellikler

- Belge sınırını otomatik bulma: kadraj dışına taşan uzun fişler, renkli kağıtlar ve içinde reklam bloğu olan fişler dahil
- 4 noktalı perspektif dönüşümü ile eğik çekimi kuşbakışı düz sayfaya çevirme
- Gölge ve eşit olmayan aydınlatmayı temizleyen siyah-beyaz tarayıcı modu
- Renkleri koruyan, kontrastı artırılmış renkli mod (CLAHE + keskinleştirme)
- Güvenilir sınır bulunamazsa fotoğrafı yanlış kırpmak yerine tam kare kullanma ve bunu güven skoruyla bildirme
- Her aşamayı gösteren 6 panelli işlem görselleştirmesi
- Tekli, toplu klasör ve canlı kamera modları
- Toplu işlem sonrası kategoriye göre filtrelenebilen HTML sonuç galerisi
- Sentetik test belgesi üretici ve pytest test paketi

---

## Teknik Yaklaşım

### 1. Morfolojik Kapama ile Yazıların Silinmesi (`cv2.MORPH_CLOSE`)

Bir belge görüntüsünde satırlar, karakterler, tablolar ve logolar kenar dedektörlerini yanıltır; algoritma gerçek kağıt sınırı yerine iç çizgileri köşe olarak seçer.

**Çözüm:** Görüntü 600 piksele küçültülür ve renkli görüntüye eliptik `15×15` yapısal öğe ile iki kez `MORPH_CLOSE` uygulanır. Koyu ve yapısal öğeden küçük her şey (karakterler, ince çizgiler) silinir; kağıt tek renkli düz bir yüzeye, kenarları ise keskin sınırlara dönüşür. Sonraki tüm adımlar bu kapanmış görüntü üzerinde çalışır.

### 2. Üç Kaynaktan Aday Dörtgen Üretimi

Tek bir yönteme güvenmek yerine üç bağımsız kaynaktan 4 köşeli aday toplanır:

| Kaynak | Yöntem | Güçlü olduğu durum |
|---|---|---|
| Kenar | Gri, A, B ve doygunluk kanallarında Canny → kontur → dışbükey zarf → Douglas-Peucker / en büyük alanlı dörtgen | Belge zeminden net ayrışıyorsa |
| Bölge | Otsu ve K-means renk kümeleri ile maske → artan çekirdekli morfolojik açma (köprü koparma) ve kapama (reklam şeritlerini birleştirme) → bağlı bileşenler | Kenarı kopuk veya düşük kontrastlı belgeler |
| Doğru | Hough doğruları + **görüntü sınırları sanal doğru olarak** → 2 yatay × 2 dikey kesişim | Kadraj dışına taşan uzun fişler |

### 3. LAB Renk Uzayında Aday Puanlama

Her adayın her kenarı iki ölçütle puanlanır:

- **Hizalı gradyan:** Kenar boyunca LAB gradyanı kenar normaline paralel ve mutlak olarak güçlü mü? Yazı ve zemin dokusu rastgele yönlü olduğundan elenir.
- **İç/dış renk ayrımı:** Kenarın iç tarafı kağıt rengine (adayın iç bölgesinin medyanı) yakın, dış tarafı uzak mı?

Görüntü sınırına dayanan kenarlar ancak kağıt rengi gerçekten kadrajın dışına devam ediyorsa puan alır. Bunlara ek olarak üç kural uygulanır:

- **Kağıt zeminden açıktır:** İçi, dışındaki şeritten belirgin biçimde koyu olan dörtgenin puanı düşürülür. Böylece kağıdın yanındaki perde, koyu dosya veya ahşap masa "belge" seçilmez. Renkli kağıtlar (ör. beyaz örtü üzerindeki pembe makbuz) cezaya takılmasın diye ceza yalnızca büyük farkta başlar.
- **Baskı bloğu değil, dış sınır:** Belge içindeki reklam, tablo ve logo blokları da güçlü dörtgenler oluşturur. En iyi adayı kapsayan, yakın puanlı ve **iç bloktan belirgin şekilde açık, tek tip kağıt halkası** olan aday belgenin dış sınırı kabul edilir.
- **Yarım kağıt değil, tüm sayfa:** Seçilen dörtgeni çevreleyen halkanın önemli bir kısmı iç bölgeyle aynı kağıt rengindeyse, katlanma çizgisinde veya barkod şeridinde bölünmüş yarım bir belge seçilmiştir; kapsayan büyük aday tercih edilir.

Hiçbir aday yeterince güçlü değilse belge kadrajı dolduruyordur (düz tarama) ya da sınırı güvenilir biçimde bulunamamıştır; bu durumda fotoğraf yanlış kırpılmaz, tam kare kullanılır.

### 4. Gölge Temizleme

Düzeltilmiş belgenin gri tonunda, görüntü boyutuna göre ölçeklenen bir çekirdekle morfolojik kapama yapılarak yazısız "kağıt arka planı" kestirilir. Görüntü bu arka plana bölünerek gölge ve eşit olmayan aydınlatma silinir, ardından Gaussian adaptif eşikleme uygulanır. Normalize görüntüde zaten açık olan pikseller beyaza sabitlenerek kağıt zeminindeki karıncalanma engellenir.

---

## 3 Aşamalı Sistem Mimarisi

```
Ham Fotoğraf
     │
     ▼
┌──────────────────────────────────────────┐
│  Aşama 1 — detector.py                   │
│  • Morfolojik Kapama (MORPH_CLOSE)       │
│  • Aday üretimi: Canny + Otsu/K-means    │
│    maskeleri + Hough doğruları           │
│  • LAB'de hizalı gradyan + renk ayrımı   │
│    ile kenar puanlama                    │
│  • Baskı bloğu → dış sınır kuralı        │
│  • Zayıf adaylarda tam kare              │
└──────────────┬───────────────────────────┘
               │ 4 köşe koordinatı
               ▼
┌──────────────────────────────────────────┐
│  Aşama 2 — enhancer.py                   │
│  • 4-Nokta Perspektif Dönüşümü           │
│  • Morfolojik arka plan kestirimi ile    │
│    aydınlatma normalizasyonu             │
│  • Adaptif Gaussian Eşikleme             │
│  • Renkli mod: CLAHE + Keskinleştirme    │
└──────────────┬───────────────────────────┘
               │ düzeltilmiş belge
               ▼
┌──────────────────────────────────────────┐
│  Aşama 3 — visualizer.py                 │
│  • 2×3 Karşılaştırma Gösterge Paneli     │
│  • İşlem süresi ve koordinat özeti       │
│  • Tekli / Toplu / Canlı kamera modu     │
└──────────────────────────────────────────┘
```

---

## Klasör Yapısı

```
MorphoScan/
├── main.py                  # CLI giriş noktası
├── requirements.txt
├── .gitignore
├── LICENSE
├── README.md
├── src/
│   ├── __init__.py
│   ├── detector.py          # Aşama 1: Kenar tespiti ve köşe bulma
│   ├── enhancer.py          # Aşama 2: Perspektif düzeltme ve iyileştirme
│   ├── visualizer.py        # Aşama 3: Görsel panel ve çalışma modları
│   ├── gallery.py           # Toplu işlem sonuçları için HTML galeri
│   └── utils.py             # Yardımcılar ve sentetik örnek üretici
├── tests/
│   ├── conftest.py          # Bilinen köşeli sentetik sahne üretici
│   ├── test_detector.py     # Köşe tespiti: eğik, perspektifli, gölgeli sahneler
│   ├── test_enhancer.py     # Perspektif düzeltme ve gölge temizleme
│   ├── test_utils.py        # Köşe sıralama ve yeniden boyutlandırma
│   ├── test_real_samples.py # Gerçek fotoğraflarda regresyon testi
│   └── expected_corners.json# Gözle doğrulanmış beklenen sonuçlar
├── scripts/
│   └── sonuc_grafigi.py     # Beklenen sonuçlardan doğruluk grafiği üretir
├── docs/
│   └── sonuc_grafigi.png    # README'deki doğruluk grafiği
├── data/
│   └── samples/             # Test görüntüleri (depoya eklenmez, aşağıya bakın)
└── outputs/                 # İşlenmiş taramalar ve gösterge paneli görüntüleri
    └── .gitkeep
```

---

## Kurulum ve Kullanım

### 1. Depoyu Klonlayın

```bash
git clone https://github.com/FrostSue/MorphoScan.git
cd MorphoScan
```

### 2. Sanal Ortam Oluşturun ve Bağımlılıkları Yükleyin

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Sentetik Örnek Veriler Üretin

```bash
python main.py --generate-samples
```

Bu komut `data/samples/` dizinine 5 adet sentetik, eğik ve gölgeli örnek belge üretir.

### 4. Tek Görüntü İşleme

```bash
# Siyah-beyaz tarayıcı çıktısı (varsayılan)
python main.py --image data/samples/ornek_belge_01.jpg

# Renkli, kontrast iyileştirilmiş çıktı
python main.py --image data/samples/ornek_belge_01.jpg --mode color
```

### 5. Toplu Klasör İşleme

```bash
python main.py --batch data/samples/
python main.py --batch data/samples/ --mode color
```

Toplu işlem bitince `outputs/gallery.html` üretilir. Bu dosyayı tarayıcıda açtığınızda her görüntünün 6 panelli işlem gösterge panelini ve tarama çıktısını yan yana görebilir, kategoriye göre filtreleyebilir ve görsele tıklayarak tam ekran inceleyebilirsiniz. Görüntüleyicide fare tekerleği imlecin olduğu noktaya yakınlaştırır (10 kata kadar), sürüklemek kaydırır, çift tık büyütür veya sığdırır; `←` `→` tuşları görseller arasında geçer, `+` `-` `0` yakınlaştırmayı kontrol eder. Dokunmatik ekranda iki parmakla yakınlaştırma da desteklenir.

### 6. Canlı Kamera Modu

```bash
python main.py --webcam
python main.py --webcam --mode color
```

Kamera önizlemesinde:
- **BOŞLUK tuşu** → Belgeyi tara ve `outputs/` dizinine kaydet
- **Q veya ESC** → Çıkış

### 7. Özel Çıktı Dizini

```bash
python main.py --image belge.jpg --output-dir sonuclar/
```

---

## Testler

```bash
pip install pytest
python -m pytest tests -v
```

- **Sentetik testler** her ortamda çalışır. Köşeleri bilinen eğik, perspektifli, gölgeli ve farklı zeminli sayfalar üretilir; bulunan köşelerin gerçek köşelere uzaklığı ölçülür. Ayrıca baskı bloğu tuzağı, koyu zemin tuzağı, kareyi dolduran düz tarama, perspektif düzeltme boyutu ve gölge temizleme test edilir.
- **Gerçek fotoğraf testleri** `data/samples/` klasöründe bulunan görselleri `tests/expected_corners.json` dosyasındaki gözle doğrulanmış sonuçlarla karşılaştırır (IoU > 0,85). Klasörde olmayan görseller atlanır. Bilinen sınırlamalar beklenen hata (`xfail`) olarak işaretlidir; iyileşme olduğunda görünür hale gelir.

Gerçek test fotoğrafları farklı lisanslara sahip olduğundan depoya eklenmez. Fotoğrafların çoğu Wikimedia Commons'tan alınmıştır.

---

## Test Sonuçları ve Bilinen Sınırlamalar

Sistem 38 görüntü üzerinde tek tek görsel olarak doğrulanmıştır: 33 gerçek fotoğraf (fatura, makbuz, bilet, form, el yazısı belge) ve 5 sentetik belge. Görüntü başına ortalama süre yaklaşık 0,5 saniyedir.

![MorphoScan doğruluk grafiği: 38 görüntünün 26'sında (%68) doğru sonuç, 34'ünde (%89) yanlış kırpma yok](docs/sonuc_grafigi.png)

- **Doğru sonuç oranı %68 (26/38):** Belge sınırı doğru bulunan 23 görüntü ile kareyi zaten dolduran 3 düz tarama.
- **Yanlış kırpmama oranı %89 (34/38):** Sistem emin olmadığında fotoğrafı kırpmak yerine tam kare kullanır. Bu durumda belge kaybolmaz ama zemin de çıktıda kalır.
- **Kategori farkı:** Düz zemin üzerindeki belge fotoğrafları ve sentetik belgeler %100 doğru işlenir. Elde tutulan, kıvrık veya renkli çerçeveli bilet ve makbuzlar en zorlu gruptur.

Grafik, gözle doğrulanmış sonuçların tutulduğu `tests/expected_corners.json` dosyasından üretilir ve sonuçlar değiştikçe `python scripts/sonuc_grafigi.py` komutuyla güncellenir.

| Sonuç | Görüntü | Açıklama |
|---|---|---|
| Belge sınırı doğru bulundu | 23 | Kadraj dışına taşan uzun fişler, reklam bloklu fişler, renkli makbuzlar, elde tutulan biletler |
| Tam kare, doğru sonuç | 3 | Düz taramalar ve kareyi dolduran sayfalar |
| Tam kare, sınır bulunamadı | 8 | Belge kırpılmaz ama zemin de çıktıda kalır |
| Yanlış bölge | 4 | Aşağıdaki sınırlamalar |

Sınırın bulunamadığı veya yanlış bulunduğu durumlar:

- **Beyaz üstünde beyaz:** Beyaz fiş beyaz duvar veya örtü üzerindeyse kenar neredeyse hiç kontrast üretmez.
- **Bükülmüş ve kıvrık kağıt:** Elde tutulan veya kenarları kıvrılmış fişlerin kenarı düz değildir. 4-nokta perspektif dönüşümü düzlemsel bir dörtgen varsayar ve kıvrımı düzeltemez.
- **Dokulu zemin:** Granit veya desenli kumaş gibi yoğun dokulu zeminler kenar kanıtını bastırır.
- **Kenarı kapatan el:** Parmak veya kol kağıdın bir kenarını büyük ölçüde örtüyorsa doğru dörtgen oluşmaz.
- **Renkli çerçeveli belgeler:** Turuncu çerçeveli tren biletlerinde olduğu gibi belgenin kenarı kağıt renginden farklıysa, içteki beyaz panel belge sanılabilir.
- **Uzun ve katlanmış belgeler:** Katlanma izi belirgin, yırtık kenarlı uzun makbuzlar katlanma çizgisinden ikiye bölünebilir.
- **Kadrajın küçük bir parçası olan belgeler:** Belge fotoğrafın çok küçük bir kısmını kaplıyorsa ve zemin karmaşıksa sistem tam kareye düşer.

Daha iyi sonuç için belgeyi kendisinden koyu, düz bir zemine koyup dört köşesi de kadrajda olacak şekilde çekmek yeterlidir.

---

## Yol Haritası

- [x] Morfolojik kapama ile yazıların silinmesi ve aday dörtgen puanlama
- [x] Perspektif düzeltme, gölge temizleme, siyah-beyaz ve renkli çıktı
- [x] Toplu işlem için HTML sonuç galerisi
- [x] Sentetik ve gerçek fotoğraflarla pytest test paketi
- [ ] Bükülmüş sayfalar için eğri kenar modeli ve sayfa düzleştirme
- [ ] Seçilen köşelerin yerel kenar kanıtıyla alt piksel hassasiyetinde iyileştirilmesi
- [ ] Çok sayfalı tarama çıktısının tek PDF olarak kaydedilmesi
- [ ] Köşeleri elle düzeltmeye izin veren basit bir arayüz

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
