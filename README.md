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

MorphoScan, derin öğrenme veya OCR çerçevesi kullanmadan, yalnızca klasik dijital görüntü işleme teknikleriyle çalışır. Telefonla çekilmiş eğik ve gölgeli bir fotoğraftaki belgeyi bulur, perspektifini düzeltir ve tarayıcı çıktısına benzeyen düz, temiz bir görüntüye dönüştürür.

**Temel Sorun:** Akıllı telefonla çekilen belge fotoğraflarında şu üç sorun aynı anda ortaya çıkabilir:
1. Belge eğik veya perspektif bozukluğu içerebilir.
2. Yüzey ve kağıt benzer renkte olduğunda kenarlar soluk kalır.
3. El gölgeleri veya eşit olmayan aydınlatma okunabilirliği düşürür.

MorphoScan bu üç sorunu **Morfolojik Kapama**, **LAB renk uzayında aday dörtgen puanlama** ve **4-Nokta Perspektif Dönüşümü** ile klasik yöntemlerle çözer.

---

## Günlük Hayatta Hangi Problemi Çözüyor?

Fiş, fatura, dilekçe veya ders notu göndermemiz gerektiğinde çoğumuzun elinin altında tarayıcı değil, telefon olur. Telefonla çekilen fotoğrafta ise kağıt eğik durur, üzerine elin gölgesi düşer, arkada masa görünür. MorphoScan bu fotoğrafı tek komutla düz ve okunaklı bir sayfaya çevirir:

| Telefon fotoğrafı | MorphoScan çıktısı |
|:---:|:---:|
| <img src="docs/ornek_once.jpg" height="460" alt="Koyu masada duran, buruşuk ve üzerine gölge düşmüş market fişi"> | <img src="docs/ornek_sonra.png" height="460" alt="Aynı fişin düzleştirilmiş, gölgesiz siyah-beyaz taraması"> |

Buruşuk ve yarısı gölgede kalmış gerçek bir market fişi: masa atılmış, gölge silinmiş, yazılar okunaklı kalmış.

**Örnek kullanım:** Ay sonunda masraf bildirecek biri, biriken fişlerin fotoğraflarını tek klasöre koyar ve `python main.py --batch fisler/` komutunu çalıştırır. Her fiş için ayrı bir tarama ve hepsini orijinaliyle yan yana gösteren bir galeri oluşur. Çoğu fişte elle kırpma gerekmez; sistemin sınırından emin olamadıkları kırpılmadan bırakılır ve galeride "Tam kare" etiketiyle görünür.

| Durum | Fotoğraftaki sorun | MorphoScan ne sağlar? |
|---|---|---|
| Masraf bildirimi | Fiş eğik ve gölgeli, masa ve el de karede | Yalnızca fişi içeren, düz ve okunaklı bir kopya |
| Garanti ve iade | Termal fişlerin yazısı zamanla solar | Fiş hâlâ okunurken alınmış, kontrastı yüksek bir yedek |
| Başvuru ve dilekçe | "Taranmış belge" istenir, evde tarayıcı yoktur | Tarayıcı çıktısına benzeyen, zeminsiz bir sayfa |
| Ders notu ve el yazısı | Gölgeli defter fotoğrafı yazdırılınca griye boğulur | Beyaz kağıt üzerinde siyah yazı |
| Kişisel bilgi içeren belge | Belgeyi bulut tabanlı bir uygulamaya yüklemek istenmeyebilir | İnternet bağlantısı kullanmadan, tamamen kendi bilgisayarında işleme |
| Sıradan bilgisayar | Derin öğrenme modelleri büyük dosyalar ve çoğu zaman GPU ister | GPU ve model dosyası olmadan, görüntü başına yaklaşık bir saniye veya daha kısa süre |

**Ne yapmaz?** Yazıyı metne çevirmez (OCR yoktur) ve PDF üretmez; çıktı siyah-beyaz bir PNG görüntüdür. Taranan kopya, belgenin aslının yerine geçmez. Zorlandığı fotoğraflar [bilinen sınırlamalar](#bilinen-sınırlamalar) bölümünde açıkça listelenmiştir.

---

## Özellikler

- Belge sınırını otomatik bulma: kadraj dışına taşan uzun fişler, kareyi neredeyse dolduran belgeler, renkli kağıtlar ve içinde reklam bloğu olan fişler dahil
- 4 noktalı perspektif dönüşümü ile eğik çekimi kuşbakışı düz sayfaya çevirme
- Gölge ve eşit olmayan aydınlatmayı temizleyen siyah-beyaz tarayıcı çıktısı
- Güvenilir sınır bulunamazsa fotoğrafı yanlış kırpmak yerine tam kare kullanma ve bunu güven skoruyla bildirme
- İsteğe bağlı (`--panel`), ara adımları gösteren 6 panelli işlem görseli
- Tek görüntü ve toplu klasör işleme modları
- Toplu işlem sonrası orijinal ve taramayı yan yana gösteren, kategoriye göre filtrelenebilen HTML sonuç galerisi
- Sentetik test belgesi üretici ve pytest test paketi

---

## Teknik Yaklaşım

### 1. Morfolojik Kapama ile Yazıların Silinmesi (`cv2.MORPH_CLOSE`)

Bir belge görüntüsünde satırlar, karakterler, tablolar ve logolar kenar dedektörlerini yanıltır; algoritma gerçek kağıt sınırı yerine iç çizgileri köşe olarak seçer.

**Çözüm:** Görüntü 600 piksele küçültülür ve renkli görüntüye eliptik `15×15` yapısal öğe ile iki kez `MORPH_CLOSE` uygulanır. Koyu ve yapısal öğeden küçük her şey (karakterler, ince çizgiler) silinir; kağıt tek renkli düz bir yüzeye, kenarları ise keskin sınırlara dönüşür. Adayların büyük bölümü bu kapanmış görüntüden üretilir ve bütün adaylar bu görüntü üzerinde puanlanır. Perspektif düzeltme ise ayrıntı kaybolmasın diye orijinal fotoğrafa uygulanır.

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

**Güven skoru:** Dört kenarın puanı tek bir sayıda birleştirilir: `0,60 × kenarların ortalaması + 0,25 × en zayıf kenar + 0,15 × √(alan oranı)`. En zayıf kenarın ayrıca sayılması, üç kenarı sağlam ama dördüncüsü uydurma olan dörtgenleri geriye iter. En iyi adayın skoru 0,45'in altında kalırsa fotoğraf kırpılmaz. Skor bir olasılık değildir: 0,80, "%80 ihtimalle doğru" anlamına gelmez.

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
└──────────────┬───────────────────────────┘
               │ düzeltilmiş belge
               ▼
┌──────────────────────────────────────────┐
│  Aşama 3 — visualizer.py, gallery.py     │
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
│   └── expected_corners.json # Gözle doğrulanmış beklenen sonuçlar
├── scripts/
│   └── sonuc_grafigi.py     # Beklenen sonuçlardan doğruluk grafiği üretir
├── docs/
│   ├── ornek_once.jpg       # README'deki örnek fotoğraf
│   ├── ornek_sonra.png      # Aynı fotoğrafın tarama çıktısı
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
# Yalnızca tarama çıktısı
python main.py --image data/samples/ornek_belge_01.jpg

# Ara adımları gösteren 6 panelli işlem görseliyle birlikte
python main.py --image data/samples/ornek_belge_01.jpg --panel
```

Tarama `outputs/taramalar/` klasörüne yazılır. `--panel` verilirse morfolojik kapamayı, seçilen 4 köşeyi, perspektif düzeltmeyi ve süreleri gösteren işlem paneli de `outputs/paneller/` klasörüne kaydedilir. Panel, algoritmanın neden o sonucu verdiğini incelemek veya sunmak için kullanışlıdır; ancak görüntü başına yaklaşık 1 saniye ve ortalama 1,5 MB ek yük getirdiğinden varsayılan olarak kapalıdır.

### 5. Toplu Klasör İşleme

```bash
python main.py --batch data/samples/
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

Gerçek test fotoğrafları farklı lisanslara sahip olduğundan depoya eklenmez. Fotoğrafların çoğu Wikimedia Commons'tan alınmıştır. README'deki market fişi bunlardan biridir ve kamu malıdır: [Grocery Store Receipt in Vienna](https://commons.wikimedia.org/wiki/File:Grocery_Store_Receipt_in_Vienna.jpg), Grandmaster Huon.

---

## Test Sonuçları ve Bilinen Sınırlamalar

Sistem 39 görüntü üzerinde tek tek görsel olarak doğrulanmıştır: 34 gerçek fotoğraf (fatura, makbuz, bilet, form, el yazısı belge) ve 5 sentetik belge. Geliştirme bilgisayarında görüntü başına ortalama süre 0,6-0,8 saniyedir; işlem paneli buna yaklaşık 1 saniye ekler.

Doğruluk oranı **yalnızca 34 gerçek fotoğraftan** hesaplanır. Sentetik belgeler düz zemin ve temiz kenarlarla üretildiği için kolaydır; orana katılsalar sonucu olduğundan iyi gösterirler. Bu yüzden grafikte ayrı bir satırda gösterilirler.

Bu fotoğrafların bir bölümü geliştirme sırasında hataları bulup düzeltmek için de kullanılmıştır. Oran bu nedenle bağımsız bir test kümesinin sonucu değildir; sistemin hiç görmediği fotoğraflarda daha düşük çıkabilir.

![MorphoScan doğruluk grafiği: 34 gerçek fotoğrafın 24'ünde (%71) doğru sonuç, 7'si kırpılmadan bırakıldı, 3'ü yanlış kırpıldı](docs/sonuc_grafigi.png)

Her fotoğrafın sonucu üç gruptan birine girer:

- **Doğru, %71 (24/34):** Çıktı tam olarak istenen şeydir. 21 fotoğrafta belge bulundu, düzleştirildi ve yalnızca kağıt kaldı. 3 fotoğraf zaten düz bir taramaydı; kırpmamak doğru cevaptı.
- **Kırpılmadan bırakıldı, %21 (7/34):** Sistem belge sınırından emin olamadı ve fotoğrafı olduğu gibi bıraktı. Belgenin hiçbir parçası kaybolmaz, ancak masa veya zemin çıktıda kalır ve eğiklik düzelmez. Bu sonuç doğru sayılmaz.
- **Yanlış kırpıldı, %9 (3/34):** Yanlış bölge seçildi; belgenin bir kısmı kesildi veya belge yerine başka bir alan alındı.

Kısacası sistem işini gerçek fotoğrafların %71'inde tam yapar ve %91'inde (24 + 7 = 31 fotoğraf) belgeye zarar vermez. Bir sınavla kıyaslanırsa 34 sorunun 24'ü doğru, 7'si boş, 3'ü yanlış. 5 sentetik belgenin 4'ü doğru işlenir; birinde sayfayı bölen belirgin gölge kağıt kenarı sanılır.

Kategoriler arasında belirgin fark vardır: belge fotoğraflarının 8'i de doğru işlenir. En zorlu gruplar form ve dilekçeler (4 fotoğrafın 1'i doğru) ile biletlerdir (5 fotoğrafın 2'si doğru). Formlarda nedenler belgenin kadrajda küçük kalması, granit zemin ve kağıdın kenarını kapatan el; biletlerde ise renkli çerçeve veya baskı bandı ve bulanık zemindir. Bu gruplarda az sayıda fotoğraf olduğundan oranları kesin değil, yön gösteren değerler olarak okumak gerekir.

Grafik, gözle doğrulanmış sonuçların tutulduğu `tests/expected_corners.json` dosyasından üretilir ve sonuçlar değiştikçe `python scripts/sonuc_grafigi.py` komutuyla güncellenir.

| Sonuç | Gerçek fotoğraf | Sentetik | Açıklama |
|---|---|---|---|
| Belge sınırı doğru bulundu | 21 | 4 | Kadraj dışına taşan uzun fişler, ince bir zemin şeridiyle kareyi neredeyse dolduran belgeler, birkaç yerden katlanmış uzun makbuzlar, reklam bloklu fişler, renkli makbuzlar, elde tutulan biletler |
| Tam kare, doğru sonuç | 3 | 0 | Düz taramalar ve kareyi dolduran sayfalar |
| Tam kare, sınır bulunamadı | 7 | 0 | Belge kırpılmaz ama zemin de çıktıda kalır |
| Yanlış bölge | 3 | 1 | Aşağıdaki sınırlamalar |

### Neden Üç Aday Kaynağı?

Aynı 34 fotoğraf, derslerde sık anlatılan basit yöntemle (Canny kenarları → en büyük 4 köşeli kontur, aynı en küçük alan sınırıyla) ve kaynaklar tek tek açılarak da işlenmiştir:

| Yöntem | Doğru | Kırpılmadan bırakılan | Yanlış kırpılan |
|---|---|---|---|
| Canny + en büyük 4 köşeli kontur | 10 | 22 | 2 |
| Yalnızca kenar adayları | 13 | 17 | 4 |
| Yalnızca bölge adayları | 16 | 12 | 6 |
| Yalnızca doğru adayları | 18 | 10 | 6 |
| **Üç kaynak birlikte (MorphoScan)** | **24** | **7** | **3** |

Her kaynak farklı fotoğraflarda başarılı olur; birlikte kullanıldıklarında hem doğru sonuç artar hem de tek kaynağa göre yanlış kırpma azalır. Basit yöntem az yanlış yapar, çünkü 34 fotoğrafın 22'sinde kırpacak bir belge sınırı bulamaz.

### Bilinen Sınırlamalar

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
