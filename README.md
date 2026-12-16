# MorphoScan

> **Morfolojik İşlemler ve Perspektif Dönüşümü Tabanlı Akıllı Belge Tarama Sistemi**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-orange?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-red)
![Lisans](https://img.shields.io/badge/Lisans-MIT-lightgrey)

---

## Proje Özeti

MorphoScan, derin öğrenme veya ağır OCR çerçeveleri kullanmadan, yalnızca klasik dijital görüntü işleme teknikleriyle eğik, gölgeli veya düşük kontrastlı belge fotoğraflarını düzleştirilmiş, tarayıcı kalitesinde çıktılara dönüştüren tam otomasyon bir sistemdir.

**Temel Sorun:** Akıllı telefonla çekilen belge fotoğraflarında şu üç sorun aynı anda ortaya çıkabilir:
1. Belge eğik veya perspektif bozukluğu içerebilir.
2. Yüzey ve kağıt benzer renkte olduğunda kenarlar soluk kalır.
3. El gölgeleri veya eşit olmayan aydınlatma okunabilirliği düşürür.

MorphoScan bu üç sorunu **Morfolojik Kapama**, **LAB renk uzayında aday dörtgen puanlama** ve **4-Nokta Perspektif Dönüşümü** ile klasik yöntemlerle çözer.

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

Görüntü sınırına dayanan kenarlar ancak kağıt rengi gerçekten kadrajın dışına devam ediyorsa puan alır. Belge içindeki baskı blokları (reklam, tablo, logo) güçlü dörtgenler oluşturduğu için ek bir kural uygulanır: en iyi adayı kapsayan, yakın puanlı ve **iç bloktan belirgin şekilde açık, tek tip kağıt halkası** olan aday belgenin dış sınırı kabul edilir. Hiçbir aday yeterince güçlü değilse belge kadrajı dolduruyordur (düz tarama) ve tam kare kullanılır.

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
├── data/
│   └── samples/             # Örnek görüntüler (otomatik üretilebilir)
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

Toplu işlem bitince `outputs/gallery.html` üretilir. Bu dosyayı tarayıcıda açtığınızda her görüntünün 6 panelli işlem gösterge panelini ve tarama çıktısını yan yana görebilir, kategoriye göre filtreleyebilir ve görsele tıklayarak tam ekran inceleyebilirsiniz.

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

## Test Sonuçları ve Bilinen Sınırlamalar

Sistem 21 görüntü üzerinde tek tek görsel olarak doğrulanmıştır: 8 gerçek belge fotoğrafı, 8 gerçek fatura/makbuz fotoğrafı ve 5 sentetik belge. Görüntü başına ortalama süre yaklaşık 0,5 saniyedir; bunun yaklaşık 300 ms'si köşe tespitidir.

- **18 görüntüde** belge sınırı doğru bulunur. Kadraj dışına taşan uzun fişler, içinde reklam bloğu bulunan fişler, düz taramalar ve pembe/renkli makbuzlar da bu gruptadır.
- **3 görüntüde** güvenilir bir kenar bulunamadığından tam kare kullanılır. Belge eksik kırpılmaz ama zemin de çıktıda kalır:
  - Beyaz fişin beyaz duvar veya beyaz masa örtüsü üzerinde olduğu, kenarın neredeyse hiç kontrast üretmediği çekimler.
  - Elde tutulan ve **bükülmüş** belgeler. 4-nokta perspektif dönüşümü düzlemsel bir dörtgen varsayar ve kağıt kıvrımını düzeltemez.

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
