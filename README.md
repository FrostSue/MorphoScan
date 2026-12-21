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

- Belge sınırını otomatik bulma: kadraj dışına taşan uzun fişler, kareyi neredeyse dolduran belgeler, renkli kağıtlar ve içinde reklam bloğu olan fişler dahil
- 4 noktalı perspektif dönüşümü ile eğik çekimi kuşbakışı düz sayfaya çevirme
- Gölge ve eşit olmayan aydınlatmayı temizleyen siyah-beyaz tarayıcı modu
- Renkleri koruyan, kontrastı artırılmış renkli mod (CLAHE + keskinleştirme)
- Güvenilir sınır bulunamazsa fotoğrafı yanlış kırpmak yerine tam kare kullanma ve bunu güven skoruyla bildirme
- İsteğe bağlı (`--panel`), ara adımları gösteren 6 panelli işlem görseli
- Tek görüntü ve toplu klasör işleme modları
- Toplu işlem sonrası orijinal ve taramayı yan yana gösteren, kategoriye göre filtrelenebilen HTML sonuç galerisi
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
| Doğru | Hough doğruları, **kenar şeridi doğruları** ve **sanal doğru olarak görüntü sınırları** → 2 yatay × 2 dikey kesişim | Kadraj dışına taşan uzun fişler, kareyi neredeyse dolduran belgeler |

**Kenar şeridi doğruları:** Belge kareyi neredeyse doldurduğunda zemin yalnızca ince bir şerit olarak kalır. Açık renkli ve dokulu bir zeminde (ör. açık ahşap masa) morfolojik kapama bu şeridi kağıda benzetir; Hough ise en uzun çizgiler arasına belgenin içindeki tablo çizgilerini alır ve kağıdın kenarı aday listesine giremez. Bu yüzden kapanmamış görüntüde her kenardan içeri doğru ilk belirgin koyu → açık basamak bulunur ve bu noktalara RANSAC ile doğru oturtulur. Hafif kıvrık kağıtta kenar tam düz olmadığından doğru, kenarın ortalamasını izleyecek şekilde geniş toleransla oturtulur.

### 3. LAB Renk Uzayında Aday Puanlama

Her adayın her kenarı iki ölçütle puanlanır:

- **Hizalı gradyan:** Kenar boyunca LAB gradyanı kenar normaline paralel ve mutlak olarak güçlü mü? Yazı ve zemin dokusu rastgele yönlü olduğundan elenir.
- **İç/dış renk ayrımı:** Kenarın iç tarafı kağıt rengine (adayın iç bölgesinin medyanı) yakın, dış tarafı uzak mı?

Görüntü sınırına dayanan kenarlar ancak kağıt rengi gerçekten kadrajın dışına devam ediyorsa puan alır. Bunlara ek olarak üç kural uygulanır:

- **Kağıt zeminden açıktır:** İçi, dışındaki şeritten belirgin biçimde koyu olan dörtgenin puanı düşürülür. Böylece kağıdın yanındaki perde, koyu dosya veya ahşap masa "belge" seçilmez. Renkli kağıtlar (ör. beyaz örtü üzerindeki pembe makbuz) cezaya takılmasın diye ceza yalnızca büyük farkta başlar.
- **Baskı bloğu değil, dış sınır:** Belge içindeki reklam, tablo ve logo blokları da güçlü dörtgenler oluşturur. En iyi adayı kapsayan, yakın puanlı ve **iç bloktan belirgin şekilde açık, tek tip kağıt halkası** olan aday belgenin dış sınırı kabul edilir.
- **Yarım kağıt değil, tüm sayfa:** Seçilen dörtgeni çevreleyen halkanın önemli bir kısmı iç bölgeyle aynı kağıt rengindeyse, katlanma çizgisinde veya barkod şeridinde bölünmüş yarım bir belge seçilmiştir; kapsayan büyük aday tercih edilir. Kural en fazla üç adım tekrarlanır, böylece birkaç yerden katlanmış uzun bir makbuzun dış sınırına bölme bölme ulaşılır. İlk adımdan sonraki her dış aday tek başına da güven eşiğini geçmelidir.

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
│    maskeleri + Hough ve kenar şeridi     │
│    doğruları                             │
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
│  • Taramayı outputs/taramalar'a kaydeder │
│  • İsteğe bağlı (--panel) 2×3 işlem      │
│    paneli: outputs/paneller              │
│  • Toplu işlemde HTML galeri             │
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
│   ├── visualizer.py        # Aşama 3: Tarama çıktısı ve isteğe bağlı işlem paneli
│   ├── gallery.py           # Toplu işlem sonuçları için HTML galeri
│   └── utils.py             # Yardımcılar ve sentetik örnek üretici
├── tests/
│   ├── conftest.py          # Bilinen köşeli sentetik sahne üretici
│   ├── test_cli.py          # Uçtan uca: çıktı klasörleri, galeri, hatalı girdiler
│   ├── test_detector.py     # Köşe tespiti: eğik, gölgeli, katlanmış sahneler
│   ├── test_enhancer.py     # Perspektif düzeltme ve gölge temizleme
│   ├── test_utils.py        # Dosya okuma/yazma, köşe sıralama, örnek üretici
│   ├── test_real_samples.py # Gerçek fotoğraflarda regresyon testi
│   └── expected_corners.json# Gözle doğrulanmış beklenen sonuçlar
├── scripts/
│   └── sonuc_grafigi.py     # Beklenen sonuçlardan doğruluk grafiği üretir
├── docs/
│   └── sonuc_grafigi.png    # README'deki doğruluk grafiği
├── data/
│   └── samples/             # Test görüntüleri (depoya eklenmez, aşağıya bakın)
└── outputs/                 # Çıktılar (depoya eklenmez)
    ├── taramalar/           # Tarama sonuçları
    ├── paneller/            # 6 panelli işlem görselleri (yalnızca --panel ile)
    └── gallery.html         # Toplu işlem galerisi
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

Bu komut `data/samples/` dizinine 5 adet sentetik, eğik ve gölgeli örnek belge üretir. Üretim sabit tohumludur: her makinede aynı belgeler çıkar ve testler bunların gerçek köşelerini bilir.

### 4. Tek Görüntü İşleme

```bash
# Siyah-beyaz tarayıcı çıktısı (varsayılan)
python main.py --image data/samples/ornek_belge_01.jpg

# Renkli, kontrast iyileştirilmiş çıktı
python main.py --image data/samples/ornek_belge_01.jpg --mode color

# Ara adımları gösteren 6 panelli işlem görseliyle birlikte
python main.py --image data/samples/ornek_belge_01.jpg --panel
```

Tarama `outputs/taramalar/` klasörüne yazılır. `--panel` verilirse morfolojik kapamayı, seçilen 4 köşeyi, perspektif düzeltmeyi ve süreleri gösteren işlem paneli de `outputs/paneller/` klasörüne kaydedilir. Panel, algoritmanın neden o sonucu verdiğini incelemek veya sunmak için kullanışlıdır; ancak görüntü başına yaklaşık 1 saniye ve 1-3 MB ek yük getirdiğinden varsayılan olarak kapalıdır.

### 5. Toplu Klasör İşleme

```bash
python main.py --batch data/samples/
python main.py --batch data/samples/ --mode color
python main.py --batch data/samples/ --panel
```

Klasördeki bozuk veya okunamayan dosyalar atlanır ve işlem sonunda listelenir. Aynı adlı farklı uzantılı dosyaların (`fis.jpg`, `fis.png`) çıktıları birbirinin üzerine yazılmaz, adlarına uzantı eklenir. `--image` ile `--batch` birlikte kullanılamaz.

Toplu işlem bitince `outputs/gallery.html` üretilir. Bu dosyayı tarayıcıda açtığınızda her görüntünün orijinalini ve tarama çıktısını yan yana (`--panel` ile işlem panelini ve taramayı alt alta) görebilir, kategoriye göre filtreleyebilir ve görsele tıklayarak tam ekran inceleyebilirsiniz. Görüntüleyicide fare tekerleği imlecin olduğu noktaya yakınlaştırır (10 kata kadar), sürüklemek kaydırır, çift tık büyütür veya sığdırır; `←` `→` tuşları görseller arasında geçer, `+` `-` `0` yakınlaştırmayı kontrol eder. Dokunmatik ekranda iki parmakla yakınlaştırma da desteklenir.

### 6. Özel Çıktı Dizini

```bash
python main.py --image belge.jpg --output-dir sonuclar/
```

---

## Testler

```bash
pip install pytest
python -m pytest tests -v
```

- **Sentetik testler** her ortamda çalışır. Köşeleri bilinen eğik, perspektifli, gölgeli ve farklı zeminli sayfalar üretilir; bulunan köşelerin gerçek köşelere uzaklığı ölçülür. Ayrıca baskı bloğu tuzağı, koyu zemin tuzağı, kareyi dolduran düz tarama, iki yerden katlanmış makbuz, perspektif düzeltme boyutu ve gölge temizleme test edilir.
- **Uçtan uca testler** programı komut satırından çalıştırır: çıktı klasörleri, galeri bağlantıları, Türkçe karakterli klasör yolları, bozuk dosyalar ve ad çakışmaları denetlenir.
- **Gerçek fotoğraf testleri** `data/samples/` klasöründe bulunan görselleri `tests/expected_corners.json` dosyasındaki gözle doğrulanmış sonuçlarla karşılaştırır: örtüşme (IoU) 0,85'ten büyük olmalı ve hiçbir köşe görüntü köşegeninin %3'ünden fazla kaymamalıdır. Köşe kontrolü önemlidir, çünkü kareyi dolduran bir belgede yamuk bir sonuç bile yüksek örtüşme verir. Klasörde olmayan görseller atlanır. Bilinen sınırlamalar beklenen hata (`xfail`) olarak işaretlidir; iyileşme olduğunda görünür hale gelir.

Gerçek test fotoğrafları farklı lisanslara sahip olduğundan depoya eklenmez. Fotoğrafların çoğu Wikimedia Commons'tan alınmıştır.

---

## Test Sonuçları ve Bilinen Sınırlamalar

Sistem 39 görüntü üzerinde tek tek görsel olarak doğrulanmıştır: 34 gerçek fotoğraf (fatura, makbuz, bilet, form, el yazısı belge) ve 5 sentetik belge. Görüntü başına ortalama süre yaklaşık 0,6 saniyedir (işlem paneli üretilirse yaklaşık 1,5 saniye).

Doğruluk oranı **yalnızca 34 gerçek fotoğraftan** hesaplanır. Sentetik belgeler düz zemin ve temiz kenarlarla üretildiği için kolaydır; orana katılsalar sonucu olduğundan iyi gösterirler. Bu yüzden grafikte ayrı bir satırda gösterilirler.

![MorphoScan doğruluk grafiği: 34 gerçek fotoğrafın 24'ünde (%71) doğru sonuç, 7'si kırpılmadan bırakıldı, 3'ü yanlış kırpıldı](docs/sonuc_grafigi.png)

Her fotoğrafın sonucu üç gruptan birine girer:

- **Doğru, %71 (24/34):** Çıktı tam olarak istenen şeydir. 21 fotoğrafta belge bulundu, düzleştirildi ve yalnızca kağıt kaldı. 3 fotoğraf zaten düz bir taramaydı; kırpmamak doğru cevaptı.
- **Kırpılmadan bırakıldı, %21 (7/34):** Sistem belge sınırından emin olamadı ve fotoğrafı olduğu gibi bıraktı. Belgenin hiçbir parçası kaybolmaz, ancak masa veya zemin çıktıda kalır ve eğiklik düzelmez. Bu sonuç doğru sayılmaz.
- **Yanlış kırpıldı, %9 (3/34):** Yanlış bölge seçildi; belgenin bir kısmı kesildi veya belge yerine başka bir alan alındı.

Kısacası sistem işini gerçek fotoğrafların %71'inde tam yapar ve %91'inde (24 + 7 = 31 fotoğraf) belgeye zarar vermez. Bir sınavla kıyaslanırsa 34 sorunun 24'ü doğru, 7'si boş, 3'ü yanlış. 5 sentetik belgenin 4'ü doğru işlenir; birinde sayfayı bölen belirgin gölge kağıt kenarı sanılır.

- **Kategori farkı:** Düz zemin üzerindeki belge fotoğrafları %100 doğru işlenir. Elde tutulan, kıvrık veya renkli çerçeveli bilet ve makbuzlar en zorlu gruptur.

Grafik, gözle doğrulanmış sonuçların tutulduğu `tests/expected_corners.json` dosyasından üretilir ve sonuçlar değiştikçe `python scripts/sonuc_grafigi.py` komutuyla güncellenir.

| Sonuç | Gerçek fotoğraf | Sentetik | Açıklama |
|---|---|---|---|
| Belge sınırı doğru bulundu | 21 | 4 | Kadraj dışına taşan uzun fişler, ince bir zemin şeridiyle kareyi neredeyse dolduran belgeler, birkaç yerden katlanmış uzun makbuzlar, reklam bloklu fişler, renkli makbuzlar, elde tutulan biletler |
| Tam kare, doğru sonuç | 3 | 0 | Düz taramalar ve kareyi dolduran sayfalar |
| Tam kare, sınır bulunamadı | 7 | 0 | Belge kırpılmaz ama zemin de çıktıda kalır |
| Yanlış bölge | 3 | 1 | Aşağıdaki sınırlamalar |

Sınırın bulunamadığı veya yanlış bulunduğu durumlar:

- **Beyaz üstünde beyaz:** Beyaz fiş beyaz duvar veya örtü üzerindeyse kenar neredeyse hiç kontrast üretmez.
- **Bükülmüş ve kıvrık kağıt:** Elde tutulan veya kenarları kıvrılmış fişlerin kenarı düz değildir. 4-nokta perspektif dönüşümü düzlemsel bir dörtgen varsayar ve kıvrımı düzeltemez. Kıvrık kenar bir de açık renkli bir zemine (örneğin pencere pervazına) denk geliyorsa gerçek sınırın puanı bile güven eşiğinin altında kalır; sistem bu durumda fotoğrafı kırpmadan bırakır.
- **Dokulu zemin:** Granit veya desenli kumaş gibi yoğun dokulu zeminler kenar kanıtını bastırır.
- **Kenarı kapatan el:** Parmak veya kol kağıdın bir kenarını büyük ölçüde örtüyorsa doğru dörtgen oluşmaz.
- **Renkli çerçeveli belgeler:** Turuncu çerçeveli tren biletlerinde olduğu gibi belgenin kenarı kağıt renginden farklıysa, içteki beyaz panel belge sanılabilir.
- **Sayfayı bölen belirgin gölge:** Kenarı keskin bir gölge sayfayı boydan boya kesiyorsa gölgenin sınırı kağıt kenarı sanılabilir ve sayfanın yalnızca aydınlık kısmı seçilir. Sentetik üreticinin ilk 100 belgesinin 4'ünde bu hata görülür.
- **Sert ton farklı katlanmış belgeler:** Birkaç yerden katlanmış makbuzlar desteklenir; ancak bölmeler arasındaki ışık farkı çok sertse ve belge kadraj dışına taşıyorsa makbuz yine katlanma çizgisinden bölünebilir.
- **Kadrajın küçük bir parçası olan belgeler:** Belge fotoğrafın çok küçük bir kısmını kaplıyorsa ve zemin karmaşıksa sistem tam kareye düşer.

Daha iyi sonuç için belgeyi kendisinden koyu, düz bir zemine koyup dört köşesi de kadrajda olacak şekilde çekmek yeterlidir.

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
