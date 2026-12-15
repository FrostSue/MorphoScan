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

MorphoScan bu üç sorunu **Morfolojik Kapama**, **LAB Renk Uzayı + CLAHE** ve **4-Nokta Perspektif Dönüşümü** ile klasik yöntemlerle çözer.

---

## Teknik Yaklaşım — Morfolojik Kapama ve Renk Uzayı Ayrıştırması

### Morfolojik Kapama (`cv2.MORPH_CLOSE`)

Bir belge görüntüsünde satırlar, karakterler ve logolar gibi iç yapılar kenar dedektörlerini kafa karıştırır; algoritma gerçek kağıt sınırı yerine iç çizgileri köşe olarak seçer.

**Çözüm:** Büyük eliptik bir yapısal öğe (örn. `15×15` piksel) ile `MORPH_CLOSE` uygulanır. Bu işlem:
- Küçük boşlukları (karakterler arası, satırlar arası) doldurur.
- İç metin ve desenleri tek düze, düz bir bölgeye indirger.
- Yalnızca kağıdın gerçek dış sınırını ön plana çıkarır.

### LAB Renk Uzayı ve CLAHE

Beyaz kağıdın açık renkli bir yüzey üzerinde çekilen fotoğraflarında L (parlaklık) kanalı yeterli kontrast sağlamaz. LAB dönüşümünde **A** (yeşil-kırmızı) ve **B** (mavi-sarı) kanalları, insan gözünün fark edemeyeceği renk farkını matematiksel olarak ayırır.

**İşlem adımları:**
1. BGR → LAB dönüşümü.
2. L kanalına CLAHE (Kontrast Sınırlı Adaptif Histogram Eşitleme) uygulanarak düşük kontrastlı bölgeler yerel olarak güçlendirilir.
3. L, A ve B kanalları ağırlıklı olarak birleştirilir; bu kanalların ortalaması Canny giriş görüntüsü olarak kullanılır.

---

## 3 Aşamalı Sistem Mimarisi

```
Ham Fotoğraf
     │
     ▼
┌──────────────────────────────────────────┐
│  Aşama 1 — detector.py                   │
│  • Morfolojik Kapama (MORPH_CLOSE)       │
│  • LAB + CLAHE kontrast iyileştirme      │
│  • Gaussian Bulanıklaştırma              │
│  • Canny Kenar Tespiti                   │
│  • Kontur Bulma → Douglas-Peucker        │
│  • 4 Köşe Çıkarımı (yedek: minAreaRect) │
└──────────────┬───────────────────────────┘
               │ 4 köşe koordinatı
               ▼
┌──────────────────────────────────────────┐
│  Aşama 2 — enhancer.py                   │
│  • 4-Nokta Perspektif Dönüşümü           │
│  • Aydınlatma Normalizasyonu             │
│  • Adaptif Gaussian Eşikleme             │
│  • Morfolojik Açma (MORPH_OPEN)         │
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
git clone https://github.com/kullanici-adi/MorphoScan.git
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

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
