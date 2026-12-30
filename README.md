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

**Örnek kullanım:** Ay sonunda masraf bildirecek biri, biriken fişlerin fotoğraflarını tek klasöre koyar ve `python main.py --batch fisler/ --pdf` komutunu çalıştırır. Her fiş için ayrı bir tarama, hepsini orijinaliyle yan yana gösteren bir galeri ve göndermeye hazır tek bir PDF oluşur. Çoğu fişte elle kırpma gerekmez; sistemin emin olamadıkları galeride "Kontrol et" etiketiyle ayrılır.

| Durum | Fotoğraftaki sorun | MorphoScan ne sağlar? |
|---|---|---|
| Masraf bildirimi | Fiş eğik ve gölgeli, masa ve el de karede | Yalnızca fişi içeren, düz ve okunaklı bir kopya |
| Garanti ve iade | Termal fişlerin yazısı zamanla solar | Fiş hâlâ okunurken alınmış, kontrastı yüksek bir yedek |
| Başvuru ve dilekçe | "Taranmış belge" istenir, evde tarayıcı yoktur | Tarayıcı çıktısına benzeyen, zeminsiz bir sayfa |
| Ders notu ve el yazısı | Gölgeli defter fotoğrafı yazdırılınca griye boğulur | Beyaz kağıt üzerinde siyah yazı |
| Kişisel bilgi içeren belge | Belgeyi bulut tabanlı bir uygulamaya yüklemek istenmeyebilir | İnternet bağlantısı kullanmadan, tamamen kendi bilgisayarında işleme |
| Sıradan bilgisayar | Derin öğrenme modelleri büyük dosyalar ve çoğu zaman GPU ister | GPU ve model dosyası olmadan, görüntü başına ortalama bir saniye |

**Ne yapmaz?** Yazıyı metne çevirmez (OCR yoktur); çıktı siyah-beyaz bir PNG görüntüdür, PDF de bu görüntülerden oluşur ve içinde metin aranamaz. Taranan kopya, belgenin aslının yerine geçmez. Zorlandığı fotoğraflar [bilinen sınırlamalar](#bilinen-sınırlamalar) bölümünde açıkça listelenmiştir.

---

## Özellikler

- Belge sınırını otomatik bulma: kadraj dışına taşan uzun fişler, kareyi neredeyse dolduran belgeler, renkli kağıtlar ve içinde reklam bloğu olan fişler dahil
- 4 noktalı perspektif dönüşümü ile eğik çekimi kuşbakışı düz sayfaya çevirme
- Gölge ve eşit olmayan aydınlatmayı temizleyen, siyah şerit ve logoları dolu tutan siyah-beyaz tarayıcı çıktısı
- Dokulu, desenli veya kumlu çıkmış kağıtta zeminin noktalanmasını önleyen, kağıda göre ayarlanan beyazlık sınırı
- Güvenilir sınır bulunamazsa fotoğrafı yanlış kırpmak yerine tam kare kullanma ve bunu güven skoruyla bildirme
- Emin olunmayan taramaları "Kontrol et" diye işaretleme
- İsteğe bağlı (`--pdf`), bütün taramaları A4 sayfalarda toplayan tek PDF dosyası
- İsteğe bağlı (`--panel`), ara adımları ve her adımı yapan fonksiyonu gösteren 6 panelli işlem görseli
- Tek görüntü ve toplu klasör işleme modları (JPG, PNG, WebP, BMP, TIFF)
- Toplu işlem sonrası orijinal ve taramayı yan yana gösteren, ada göre aranabilen ve kategoriye göre filtrelenebilen HTML sonuç galerisi
- Telefonla çekilen fotoğrafı bilgisayarda tarayan, köşeleri elle düzeltmeye izin veren yerel web paneli
- Sentetik test belgesi üretici ve pytest test paketi

---

## Teknik Yaklaşım

### 1. Morfolojik Kapama ile Yazıların Silinmesi (`cv2.MORPH_CLOSE`)

Bir belge görüntüsünde satırlar, karakterler, tablolar ve logolar kenar dedektörlerini yanıltır; algoritma gerçek kağıt sınırı yerine iç çizgileri köşe olarak seçer.

**Çözüm:** Görüntü 600 piksele küçültülür ve renkli görüntüye eliptik `15×15` yapısal öğe ile iki kez `MORPH_CLOSE` uygulanır. Koyu ve yapısal öğeden küçük her şey (karakterler, ince çizgiler) silinir; kağıt tek renkli düz bir yüzeye, kenarları ise keskin sınırlara dönüşür. Aday dörtgenlerin büyük bölümü bu kapanmış görüntüden üretilir ve kenarların puanı bu görüntüden hesaplanır. Kapanmamış küçük kopya üç yerde kullanılır: kapamanın birbirine yapıştırdığı kenarlardan ek aday üretmek, fotoğrafın sınırına çok yakın kenarları ölçmek ve seçilen kenarın tam yerini bulmak. Perspektif düzeltme ise ayrıntı kaybolmasın diye orijinal fotoğrafa uygulanır.

### 2. Üç Kaynaktan Aday Dörtgen Üretimi

Tek bir yönteme güvenmek yerine üç bağımsız kaynaktan 4 köşeli aday toplanır:

| Kaynak | Yöntem | Güçlü olduğu durum |
|---|---|---|
| Kenar | Kapanmış ve kapanmamış görüntünün gri, A, B ve doygunluk kanallarında Canny → kontur → dışbükey zarf → Douglas-Peucker / en büyük alanlı dörtgen | Belge zeminden net ayrışıyorsa |
| Bölge | Otsu ve K-means renk kümeleri ile maske → artan çekirdekli morfolojik açma (köprü koparma) ve kapama (reklam şeritlerini birleştirme) → bağlı bileşenler | Kenarı kopuk veya düşük kontrastlı belgeler |
| Doğru | Hough doğruları, **kenar şeridi doğruları**, **kenar eğrilerinin düz parçaları** ve **sanal doğru olarak görüntü sınırları** → 2 yatay × 2 dikey kesişim | Kadraj dışına taşan uzun fişler, kareyi neredeyse dolduran, hafif kıvrık veya bir kenarı kısmen örtülü belgeler |

**Kenar şeridi doğruları:** Belge kareyi neredeyse doldurduğunda zemin yalnızca ince bir şerit olarak kalır. Açık renkli ve dokulu bir zeminde (ör. açık ahşap masa) morfolojik kapama bu şeridi kağıda benzetir; Hough ise en uzun çizgiler arasına belgenin içindeki tablo çizgilerini alır ve kağıdın kenarı aday listesine giremez. Bu yüzden kapanmamış görüntüde her kenardan içeri doğru ilk belirgin koyu → açık basamak bulunur ve bu noktalara RANSAC ile doğru oturtulur. Hafif kıvrık kağıtta kenar tam düz olmadığından doğru, kenarın ortalamasını izleyecek şekilde geniş toleransla oturtulur.

**Kenar eğrisi parçaları:** Hough yalnızca uzun ve tam düz çizgileri bulur. Hafif bombeli veya kısmen parmakla örtülü kenarlarda Canny eğrileri izlenir, Douglas-Peucker ile kırık çizgiye indirgenir ve düz parçaları doğru olarak kullanılır.

### 3. LAB Renk Uzayında Aday Puanlama

Her adayın her kenarı iki ölçütle puanlanır:

- **Hizalı gradyan:** Kenar boyunca LAB gradyanı kenar normaline paralel ve mutlak olarak güçlü mü? Yazı ve zemin dokusu rastgele yönlü olduğundan elenir.
- **İç/dış renk ayrımı:** Kenarın iç tarafı kağıt rengine (adayın iç bölgesinin medyanı) yakın, dış tarafı uzak mı?

Görüntü sınırına dayanan kenarlar ancak kağıt rengi gerçekten kadrajın dışına devam ediyorsa puan alır. Bunlara ek olarak dört kural uygulanır:

- **Kağıt zeminden açıktır:** İçi, dışındaki şeritten belirgin biçimde koyu olan dörtgenin puanı düşürülür. Böylece kağıdın yanındaki perde, koyu dosya veya ahşap masa "belge" seçilmez. Renkli kağıtlar (ör. beyaz örtü üzerindeki pembe makbuz) cezaya takılmasın diye ceza yalnızca büyük farkta başlar.
- **Baskı bloğu değil, dış sınır:** Belge içindeki reklam, tablo ve logo blokları da güçlü dörtgenler oluşturur. En iyi adayı kapsayan, yakın puanlı ve **iç bloktan belirgin şekilde açık, tek tip kağıt halkası** olan aday belgenin dış sınırı kabul edilir.
- **Yarım kağıt değil, tüm sayfa:** Katlanma çizgisi, renkli baskı bandı veya barkod şeridi sayfayı bölebilir; o zaman yarım sayfa da kusursuz bir dörtgen gibi görünür. İki belirti aranır: çevredeki halkanın önemli bir kısmı iç bölgeyle aynı kağıt rengindeyse ya da dörtgenin karşılıklı iki kenarı daha büyük bir adaya kadar **dümdüz sürüyorsa** büyük aday tercih edilir. Kural en fazla üç adım tekrarlanır, böylece birkaç yerden katlanmış uzun bir makbuzun dış sınırına bölme bölme ulaşılır. İlk adımdan sonraki her dış aday tek başına da güven eşiğini geçmelidir.
- **Küçük nesne değil, belge:** Görüntünün %8'inden küçük bir aday (masadaki kart, kalem kutusu), ancak ondan büyük ve yakın puanlı bir aday yoksa seçilir. %5'ten küçük dörtgenler hiç değerlendirilmez.

**Kenarları yerine oturtma:** En iyi 30 adayın her kenarı, çevresindeki 14 piksel içinde en güçlü renk geçişine RANSAC ile yeniden oturtulur; puan yükselmezse eski hali korunur. Seçilen dörtgenin kenarları küçük adımlarla kaydırılarak da denenir ve son olarak kapanmamış görüntüdeki kenara oturtulur, çünkü kapama köşeleri yuvarlar ve kenarı birkaç piksel kaydırır.

**Güven skoru:** Dört kenarın puanı tek bir sayıda birleştirilir: `0,60 × kenarların ortalaması + 0,25 × en zayıf kenar + 0,15 × √(alan oranı)`. En zayıf kenarın ayrıca sayılması, üç kenarı sağlam ama dördüncüsü uydurma olan dörtgenleri geriye iter. En iyi adayın skoru 0,45'in altında kalırsa fotoğraf kırpılmaz; 0,80'in altındaki ve kırpılmayan sonuçlar kontrol edilmek üzere işaretlenir. Skor bir olasılık değildir: 0,80, "%80 ihtimalle doğru" anlamına gelmez.

Hiçbir aday yeterince güçlü değilse belge kadrajı dolduruyordur (düz tarama) ya da sınırı güvenilir biçimde bulunamamıştır; bu durumda fotoğraf yanlış kırpılmaz, tam kare kullanılır.

### 4. Gölge Temizleme ve Siyah Baskının Korunması

Düzeltilmiş belgenin gri tonunda, görüntü boyutuna göre ölçeklenen bir çekirdekle morfolojik kapama yapılarak yazısız "kağıt arka planı" kestirilir. Görüntü bu arka plana bölünerek gölge ve eşit olmayan aydınlatma silinir, ardından Gaussian adaptif eşikleme uygulanır. Normalize görüntüde zaten açık olan pikseller beyaza sabitlenerek kağıt zeminindeki karıncalanma engellenir.

Bu yöntem her pikseli yakın çevresiyle karşılaştırdığından tek başına kullanıldığında geniş siyah alanların içini boşaltır: siyah bir şeridin ortasındaki pikselin çevresi de siyahtır ve kağıt sanılır. Bu yüzden kalın koyu alanlar ayrıca aranır. Dar bir kapamadan sonra bile koyu kalan yer kalın demektir; çok geniş bir kapama ise kağıdın o bölgedeki parlaklığını verir. Kağıdın yarısından koyu olan kalın alanlar siyah bırakılır. Baskı ile gölge üç kuralla ayrılır:

- **Tarama kenarına değen koyuluğa dokunulmaz.** El gölgesi, parmak ve masa kareye hep kenardan girer; baskının çevresinde ise kağıt vardır.
- **Sınırı yumuşak alana dokunulmaz.** Eşik biraz gevşetilince alan hızla büyüyorsa bu bir gölge veya ton geçişidir.
- **Üzerinde daha koyu yazı olan renkli şeride dokunulmaz.** Şerit siyaha boyansaydı yazı kaybolurdu.

**Dokulu kağıt:** Dokuma dokulu, desenli veya loş ışıkta kumlu çıkmış kağıtta zeminin kendisi yer yer koyulaşır ve sabit bir beyazlık sınırıyla nokta nokta siyah çıkar. Bu yüzden zemin karelere bölünür ve her karede ince pürüzün, yani piksellerin yakın çevresinden farkının büyüklüğü ölçülür. Pürüz büyükse sınır aşağı iner ve yalnızca zeminden belirgin koyu olan pikseller yazı sayılır; düz kağıtta sınır değişmez. Ölçümde karenin en düz çeyreğine bakılır: doku her yeri kaplar, yazının veya barkodun arasında ise düz kağıt kalır. Böylece yoğun yazı doku sanılmaz. Kısa kenarı 300 pikselden küçük belgelerde harfler de 1-2 piksel olduğundan bu kural uygulanmaz.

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
│    maskeleri + doğrular (Hough, kenar    │
│    şeridi, kenar eğrisi parçaları)       │
│  • LAB'de hizalı gradyan + renk ayrımı   │
│    ile kenar puanlama                    │
│  • Kenarları gerçek geçişe oturtma       │
│  • Baskı bloğu / yarım sayfa → dış sınır │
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
│  • Dokulu kağıtta beyazlık sınırını      │
│    zemine göre ayarlama                  │
│  • Kalın siyah baskıları dolu bırakma    │
└──────────────┬───────────────────────────┘
               │ düzeltilmiş belge
               ▼
┌──────────────────────────────────────────┐
│  Aşama 3 — visualizer.py, gallery.py,    │
│            pdf.py                        │
│  • Taramayı outputs/taramalar'a kaydeder │
│  • İsteğe bağlı (--panel) 2×3 işlem      │
│    paneli: outputs/paneller              │
│  • Toplu işlemde HTML galeri             │
│  • İsteğe bağlı (--pdf) tek PDF dosyası  │
└──────────────────────────────────────────┘
```

Ana adımları yapan fonksiyonlar, `--panel` görselindeki kutu başlıklarıyla aynı adı taşır ve panelde de yazar:

| Panel | Adım | Fonksiyon | Dosya |
|:---:|---|---|---|
| 1 | Fotoğrafı okuma ve 600 piksele küçültme | `goruntu_okuma`, `goruntu_kucultme` | `utils.py` |
| 2 | Yazıları silme | `morfolojik_kapama` | `detector.py` |
| 3 | Üç kaynaktan aday dörtgen üretme | `kenar_adaylari`, `bolge_adaylari`, `dogru_adaylari` | `detector.py` |
| 3 | Adayları puanlama ve 4 köşeyi seçme | `aday_puanlama`, `dort_kose_bulma` | `detector.py` |
| 4 | Kuşbakışı düzeltme | `perspektif_duzeltme` | `enhancer.py` |
| 5 | Gölgeyi silme ve siyah-beyaza çevirme | `golge_temizleme`, `adaptif_esikleme` | `enhancer.py` |
| 6 | Bütün adımları sırayla çalıştırma ve süre ölçme | `belge_tarama` | `visualizer.py` |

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
│   ├── pdf.py               # Taramaları tek PDF dosyasında toplar
│   └── utils.py             # Yardımcılar ve sentetik örnek üretici
├── web_panel/
│   ├── server.py            # Yerel sunucu: fotoğraf alma, sıraya koyma, tarama
│   └── static/              # Tarayıcıda açılan sayfa (HTML, CSS, JavaScript)
├── tests/
│   ├── conftest.py          # Bilinen köşeli sentetik sahne üretici
│   ├── test_cli.py          # Uçtan uca: çıktı klasörleri, galeri, hatalı girdiler
│   ├── test_detector.py     # Köşe tespiti: eğik, gölgeli, katlanmış sahneler
│   ├── test_enhancer.py     # Perspektif düzeltme ve gölge temizleme
│   ├── test_pdf.py          # PDF yapısı, sayfa yerleşimi, kayıpsız saklama
│   ├── test_utils.py        # Dosya okuma/yazma, köşe sıralama, örnek üretici
│   ├── test_web_panel.py    # Panel: yükleme, bağlantı kodu, elle köşe, silme
│   ├── test_real_samples.py # Gerçek fotoğraflarda regresyon testi
│   ├── expected_corners.json # Geliştirmede kullanılan fotoğrafların gerçek köşeleri
│   └── unseen_photos.json  # Yalnızca son ölçümde kullanılan fotoğraflar ve kaynakları
├── scripts/
│   └── sonuc_grafigi.py     # Kayıtlı sonuçlardan doğruluk grafiği üretir
├── docs/
│   ├── ornek_once.jpg       # README'deki örnek fotoğraf
│   ├── ornek_sonra.png      # Aynı fotoğrafın tarama çıktısı
│   └── sonuc_grafigi.png    # README'deki doğruluk grafiği
├── data/
│   └── samples/             # Test görüntüleri (depoya eklenmez, aşağıya bakın)
└── outputs/                 # Çıktılar (depoya eklenmez)
    ├── taramalar/           # Tarama sonuçları
    ├── paneller/            # 6 panelli işlem görselleri (yalnızca --panel ile)
    ├── gallery.html         # Toplu işlem galerisi
    ├── taramalar.pdf        # Bütün taramalar tek dosyada (yalnızca --pdf ile)
    ├── kaynaklar.json       # Hangi taramanın hangi fotoğraftan geldiği
    └── panel/               # Web paneline gönderilen fotoğraflar ve taramaları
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

# Bütün taramaları ayrıca tek PDF dosyasında topla
python main.py --batch data/samples/ --pdf
```

Desteklenen biçimler JPG, PNG, WebP, BMP ve TIFF'tir. iPhone'un HEIC biçimi okunamaz; fotoğrafı JPG'ye çevirmek veya telefonda **Ayarlar > Kamera > Biçimler > En Uyumlu** seçeneğini açmak gerekir. Klasördeki desteklenmeyen, bozuk veya okunamayan dosyalar diğerlerini engellemez ve işlem sonunda listelenir. Alt klasörlere girilmez.

Farklı fotoğraflar aynı adı taşıyorsa (`ocak/fis.jpg` ve `subat/fis.jpg` gibi) taramaları birbirinin üzerine yazılmaz, ikincisi `fis_2` adını alır. Aynı fotoğraf yeniden işlendiğinde ise eski taraması yenilenir. `--image` ile `--batch` birlikte kullanılamaz.

`--pdf` verilirse taramalar `outputs/taramalar.pdf` dosyasında toplanır: her sayfada bir tarama vardır, sayfalar A4'tür ve yatay belgeler yatay sayfaya konur. Dosya her toplu işlemde yeniden yazılır. `--image` ile kullanıldığında PDF, taramanın yanına kaydedilir.

**"Kontrol et" işareti:** Güven skoru 0,80'in altında kalan veya kırpılmayan sonuçlar işlem sonunda listelenir ve galeride işaretlenir; **Kontrol edilecekler** düğmesi yalnızca bunları gösterir. Aşağıdaki 64 gerçek fotoğrafın 32'si bu işareti alır ve hatalı 16 sonucun 13'ü bunların içindedir; işaretsiz 32 sonucun 29'u doğrudur. 0,80 sınırı da bu fotoğraflara bakılarak seçilmiştir, başka fotoğraflarda oranlar değişebilir.

Toplu işlem bitince `outputs/gallery.html` üretilir. Bu dosyayı tarayıcıda açtığınızda her görüntünün orijinalini ve tarama çıktısını yan yana (`--panel` ile işlem panelini ve taramayı alt alta) görebilir, ada göre arayabilir, kategoriye göre filtreleyebilir ve görsele tıklayarak tam ekran inceleyebilirsiniz. Görüntüleyicide fare tekerleği imlecin olduğu noktaya yakınlaştırır (10 kata kadar), sürüklemek kaydırır, çift tık büyütür veya sığdırır; `←` `→` tuşları görseller arasında geçer, `+` `-` `0` yakınlaştırmayı kontrol eder. Dokunmatik ekranda iki parmakla yakınlaştırma da desteklenir.

### 6. Özel Çıktı Dizini

```bash
python main.py --image belge.jpg --output-dir sonuclar/
```

### 7. Telefondan Tarama: Web Paneli

```bash
python web_panel/server.py
```

Panel tarayıcıda `http://localhost:8800` adresinde açılır. Fotoğraflar bilgisayardan eklenebilir ya da aynı ağdaki telefonla çekilip gönderilebilir; telefona uygulama kurmak gerekmez. **Telefonu bağla** düğmesi, telefonda açılacak adresi ve bağlantı kodunu gösterir. Gönderilen fotoğraf bilgisayarda, komut satırıyla aynı sınıflar kullanılarak taranır ve sonuç iki cihazda da görünür. Sınır yanlış bulunduysa **Köşeleri düzelt** ile dört köşe elle yerine sürüklenir.

Ek paket gerekmez, sunucu Python'un standart kütüphanesiyle yazılmıştır. Adımları yapan fonksiyonlar `web_panel/server.py` dosyasındadır:

| Adım | Fonksiyon |
|---|---|
| Bağlantı kodunu üretme ve telefonun girişini denetleme | `kod_olusturma`, `telefon_girisi`, `yetki_denetleme` |
| Telefondan gelen fotoğrafı alma ve sıraya koyma | `foto_yukleme`, `foto_ekleme` |
| Sıradaki fotoğrafı tarama | `foto_tarama` |
| Elle seçilen köşeleri denetleme ve yeniden tarama | `kose_denetleme`, `foto_degistirme` |
| Seçilenleri tek dosyada indirme, silme | `toplu_indirme`, `foto_silme` |

Fotoğraflar ve taramalar `outputs/panel/` klasöründe durur, internete gönderilmez; silinenler `silinenler` klasörüne taşınır. Kodu girmeyen cihaz fotoğrafları göremez, ancak bağlantı şifreli değildir (HTTP). Bu yüzden panel yalnızca güvenilen bir ağda veya telefonun kendi erişim noktasıyla kullanılmalıdır. `--yalniz-bu-bilgisayar` telefon erişimini kapatır, `--port` ve `--dosyalar` kapıyı ve klasörü değiştirir.

---

## Testler

```bash
pip install pytest
python -m pytest tests -v
```

- **Sentetik testler** her ortamda çalışır. Köşeleri bilinen eğik, perspektifli, gölgeli ve farklı zeminli sayfalar üretilir; bulunan köşelerin gerçek köşelere uzaklığı ölçülür. Ayrıca baskı bloğu tuzağı, koyu zemin tuzağı, kareyi dolduran düz tarama, iki yerden katlanmış makbuz, perspektif düzeltme boyutu, gölge temizleme, siyah şeridin ve renkli şerit üzerindeki yazının taramada korunması, dokulu kağıdın beyaza dönmesi ve barkod gibi yoğun baskının doku sanılmaması test edilir.
- **Uçtan uca testler** programı komut satırından çalıştırır: çıktı klasörleri, galeri bağlantıları, Türkçe karakterli klasör yolları, bozuk veya desteklenmeyen dosyalar, ad çakışmaları, "Kontrol et" işareti, PDF çıktısı ve yarıda kesilen toplu işlem denetlenir.
- **Web paneli testleri** sunucuyu gerçek bir kapıda açar ve tarayıcı gibi istek gönderir: yüklenen fotoğrafın doğru köşelerle taranması, kodsuz cihazların ve başka sitelerin reddedilmesi, elle köşe düzeltme, bozuk dosya, toplu indirme ve silme denetlenir.
- **Gerçek fotoğraf testleri** `data/samples/` klasöründe bulunan görselleri `tests/expected_corners.json` ve `tests/unseen_photos.json` dosyalarındaki elle işaretlenmiş köşelerle karşılaştırır: örtüşme (IoU) 0,85'ten büyük olmalı ve hiçbir köşe görüntü köşegeninin %3'ünden fazla kaymamalıdır. Köşe kontrolü önemlidir, çünkü kareyi dolduran bir belgede yamuk bir sonuç bile yüksek örtüşme verir. Klasörde olmayan görseller atlanır. Bilinen sınırlamalar beklenen hata (`xfail`) olarak işaretlidir; iyileşme olduğunda görünür hale gelir.

Gerçek test fotoğrafları farklı lisanslara sahip olduğundan depoya eklenmez. Fotoğrafların çoğu Wikimedia Commons'tan alınmıştır; son ölçümde kullanılan 30 fotoğrafın sayfa adresi ve lisansı `tests/unseen_photos.json` dosyasında yazar. README'deki market fişi bunlardan biridir ve kamu malıdır: [Grocery Store Receipt in Vienna](https://commons.wikimedia.org/wiki/File:Grocery_Store_Receipt_in_Vienna.jpg), Grandmaster Huon.

---

## Test Sonuçları ve Bilinen Sınırlamalar

Bir sonucun doğru sayılması için bulunan dörtgenin, belgenin **elle işaretlenmiş** köşeleriyle örtüşmesi (IoU) 0,85'ten büyük olmalı ve hiçbir köşe görüntü köşegeninin %3'ünden fazla kaymamalıdır. Kareyi zaten dolduran düz taramalarda kırpmamak da doğru sonuçtur.

Ölçüm toplam 64 gerçek fotoğrafla, iki ayrı grupta yapılmıştır:

- **Hiç görülmemiş 30 fotoğraf:** Wikimedia Commons'tan, sonuçlara bakılmadan seçilen kamera fotoğraflarıdır (fiş, bilet, form). Kod tamamlandıktan sonra ölçülmüş ve kod bu fotoğraflara göre ayarlanmamıştır. **Asıl başarı oranı budur.** Seçilen 36 fotoğrafın 6'sı, tek bir belge sayfası göstermediği için program çalıştırılmadan önce ayrılmıştır.
- **Geliştirmede kullanılan 34 fotoğraf:** Hatalar bu fotoğraflara bakılarak bulunup düzeltildiği için oranları iyimserdir.

![MorphoScan doğruluk grafiği: hiç görülmemiş 30 fotoğrafın 21'inde (%70), geliştirmede kullanılan 34 fotoğrafın 27'sinde (%79) doğru sonuç](docs/sonuc_grafigi.png)

| Sonuç | Hiç görülmemiş | Geliştirmede kullanılan | Toplam | Açıklama |
|---|---|---|---|---|
| Belge sınırı doğru bulundu | 17 | 25 | 42 | Belge düzleştirilir ve yalnızca kağıt kalır |
| Tam kare, doğru sonuç | 4 | 2 | 6 | Düz taramalar ve kareyi dolduran sayfalar |
| Tam kare, sınır bulunamadı | 4 | 2 | 6 | Belgenin hiçbir parçası kaybolmaz, ancak zemin çıktıda kalır ve eğiklik düzelmez |
| Yanlış kırpıldı | 5 | 5 | 10 | Aşağıdaki sınırlamalar |
| **Doğru oranı** | **21/30 (%70)** | **27/34 (%79)** | **48/64 (%75)** | |

Yanlış sayılan 10 fotoğrafın 6'sında belge bulunmuş, ancak bir köşe veya örtüşme kabul sınırını az farkla aşamamıştır; bu çıktılarda belge okunur, yalnızca kenarda ince bir şerit eksik veya fazladır. En zorlu grup form ve dilekçelerdir (9 fotoğrafın 6'sı doğru); makbuz ve biletlerde oran %71'dir. Gruplardaki fotoğraf sayısı az olduğundan bu oranları kesin değil, yön gösteren değerler olarak okumak gerekir.

Sentetik belgeler düz zemin ve temiz kenarlarla üretildiği için kolaydır (5'te 5 doğru) ve hiçbir orana katılmaz. Geliştirme bilgisayarında görüntü başına süre ortalama 1 saniyedir (0,5-2 saniye); işlem paneli buna yaklaşık 1 saniye ekler.

Grafik `tests/unseen_photos.json` ve `tests/expected_corners.json` dosyalarından üretilir; sonuçlar değiştikçe `python scripts/sonuc_grafigi.py` komutuyla güncellenir.

### Neden Üç Aday Kaynağı?

Geliştirmede kullanılan 34 fotoğraf, derslerde sık anlatılan basit yöntemle (Canny kenarları → en büyük 4 köşeli kontur, aynı en küçük alan sınırıyla) ve kaynaklar tek tek açılarak da işlenmiştir:

| Yöntem | Doğru | Kırpılmadan bırakılan | Yanlış kırpılan |
|---|---|---|---|
| Canny + en büyük 4 köşeli kontur | 11 | 22 | 1 |
| Yalnızca kenar adayları | 23 | 6 | 5 |
| Yalnızca bölge adayları | 20 | 4 | 10 |
| Yalnızca doğru adayları | 25 | 2 | 7 |
| **Üç kaynak birlikte (MorphoScan)** | **27** | **2** | **5** |

Tek kaynaklı satırlarda puanlama ve kenar oturtma adımları açıktır; basit yöntemle aradaki farkın çoğu bu adımlardan gelir. Kaynaklar birlikte kullanıldığında en çok doğru sonuç alınır ve yanlış kırpma tek başına kullanılan hiçbir kaynaktan fazla olmaz. Basit yöntem az yanlış yapar, çünkü 34 fotoğrafın 22'sinde kırpacak bir belge sınırı bulamaz.

### Bilinen Sınırlamalar

Sınırın bulunamadığı veya yanlış bulunduğu durumlar:

- **Beyaz üstünde beyaz:** Beyaz fiş beyaz duvar, örtü veya açık gri masa üzerindeyse kenar neredeyse hiç kontrast üretmez; fotoğraf kırpılmadan kalır.
- **Bükülmüş ve kıvrık kağıt:** 4-nokta perspektif dönüşümü düzlemsel bir dörtgen varsayar ve kıvrımı düzeltemez. Belge bulunsa bile kıvrılan köşeden ince bir şerit kesilebilir veya kenarda biraz zemin kalabilir.
- **Kenarı kapatan el, arkadaki düz nesneler:** Köşe elin altındaysa yeri tahmin edilir ve birkaç piksel kayabilir. Belgenin hemen arkasından geçen metal bir çubuk da kağıt kenarı sanılabilir.
- **Renkli çerçeveli biletler:** Turuncu veya siyah kenar bantlı biletlerde kenar kağıt renginden çok farklıysa içteki beyaz panel belge sanılabilir ya da sınır bandın dışına kayabilir.
- **Kadrajdan taşan belge ve koyu, dokulu zemin:** Bu ikisi bir araya geldiğinde kenar kanıtı güven eşiğinin altında kalabilir.
- **Sayfayı bölen gölge veya katlanma:** Belirgin bir gölgenin sınırı veya ışık farkı çok sert bir katlanma ara sıra hâlâ kağıt kenarı sanılır. Sentetik üreticinin gölgeli 150 belgesinin 3'ünde sınır bu yüzden yanlış bulunur.
- **Kadrajın küçük bir parçası olan belgeler:** Görüntünün %5'inden küçük belgeler aranmaz.

Sınır doğru bulunsa da siyah-beyaz çıktıda kaybolabilen ayrıntılar:

- **Kenara dayanan koyu şerit:** Taramanın kenarına kadar uzanan siyah şerit gölgeden ayırt edilemediği için içi beyaz kalabilir.
- **Renkli panel ve kağıda basılı desen:** Kırmızı veya yeşil panellerin ve koyu güvenlik desenlerinin bir kısmı noktalı kalabilir; üzerlerindeki açık renkli yazı zor okunabilir.
- **Dokulu kağıtta soluk yazı:** Kağıdın kendi dokusu kadar silik kurşun kalem veya mühür izi zeminle birlikte silinebilir.
- **Çok küçük baskı:** Fotoğrafta birkaç piksel kalan yazı ve işaretler siyah-beyaza çevrilirken birbirine karışabilir; belgeyi yakından çekmek ayrıntıyı artırır.

Daha iyi sonuç için belgeyi kendisinden koyu, düz bir zemine koyup dört köşesi de kadrajda olacak şekilde çekmek yeterlidir.

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
