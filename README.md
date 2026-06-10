# ESP32-CAM Yüz Tanıma ve Nesne Tespiti

ESP32-CAM modülü üzerinden WiFi ile canlı video akışı sağlayan, Python tabanlı yapay zeka ile gerçek zamanlı **yüz tanıma** ve **nesne tespiti** yapan gömülü sistem projesi.

---

## Proje Yapısı

```
cam_esp32/
├── CameraWebServer/          # ESP32 Arduino firmware
│   ├── CameraWebServer.ino   # Ana Arduino taslağı (WiFi & kamera başlatma)
│   ├── app_httpd.cpp         # HTTP sunucu yöneticileri (stream, capture)
│   ├── board_config.h        # Kamera modeli seçimi
│   ├── camera_pins.h         # GPIO pin tanımları
│   └── partitions.csv        # Flash bellek bölümleme şeması
│
├── yuz_tanima.py             # Yüz tanıma uygulaması (InsightFace)
├── baglnatı.py               # YOLO nesne tespiti
├── o.py                      # TFLite model tanılama aracı
└── me/                       # Referans yüz fotoğrafları (çalışma zamanında dolar)
```

---

## Kullanılan Teknolojiler

| Katman | Teknoloji |
|--------|-----------|
| Donanım | ESP32-CAM (AI-Thinker), PSRAM |
| Firmware | Arduino IDE, esp_camera, FreeRTOS |
| Yüz Tanıma | InsightFace (buffalo_l modeli) |
| Nesne Tespiti | TensorFlow Lite (INT8 quantized) |
| Görüntü İşleme | OpenCV, NumPy |
| İletişim | HTTP MJPEG stream |

---

## Donanım Gereksinimleri

- **ESP32-CAM** (AI-Thinker modeli)
- **PSRAM destekli** kart (UXGA çözünürlük için önerilir)
- USB-to-UART adaptör (programlama için)
- 2.4GHz WiFi ağı

### GPIO Pin Bağlantıları (AI-Thinker)

| Sinyal | GPIO |
|--------|------|
| Veri (Y2–Y9) | 5, 18, 19, 21, 36, 39, 34, 35 |
| XCLK | 0 |
| PCLK | 22 |
| VSYNC | 25 |
| HREF | 23 |
| SIOD | 26 |
| SIOC | 27 |
| PWDN | 32 |
| LED Flash | 4 |

---

## Kurulum ve Derleme

### 1. ESP32 Firmware Yükleme

**Gereksinimler:**
- Arduino IDE
- ESP32 Board Paketi (`espressif/esp32`)

**Adımlar:**

1. `CameraWebServer/CameraWebServer.ino` dosyasını Arduino IDE ile aç.
2. WiFi bilgilerini güncelle:
   ```cpp
   const char* ssid     = "WIFI_ADI";
   const char* password = "WIFI_SIFRESI";
   ```
3. Arduino IDE ayarları:
   - **Board:** AI Thinker ESP32-CAM
   - **PSRAM:** Enabled
   - **Partition Scheme:** Huge APP (3MB No OTA)
4. Kodu yükle (USB-UART adaptör ile).
5. Seri monitörde ESP32'nin aldığı IP adresini not et.

---

### 2. Python Ortamı Kurulumu

```bash
pip install opencv-python numpy requests tensorflow insightface
```

> **Not:** InsightFace modeli ilk çalıştırmada otomatik indirilir (~500MB).

---

## Kullanım

### Yüz Tanıma (`yuz_tanima.py`)

`yuz_tanima.py` dosyasında stream URL'ini ESP32'nin IP adresiyle güncelle:

```python
stream_url = "http://192.168.1.XX:81/stream"
```

Ardından çalıştır:

```bash
python yuz_tanima.py
```

**İlk çalıştırmada kayıt modu:** `me/` klasörü boşsa program otomatik olarak 10 adet referans fotoğraf çeker (1.2 saniyelik aralıklarla). Bu fotoğraflar sonraki çalıştırmalarda kimlik doğrulama için kullanılır.

**Tanıma eşiği:** Cosine benzerliği ≥ 0.45 → "Halil_Alpak" | < 0.45 → "YABANCI"

---

### YOLO Nesne Tespiti (`baglnatı.py`)

```bash
python baglnatı.py
```

TFLite INT8 modeli (`yol_best_full_int8.tflite`) ile 640×640 çözünürlükte gerçek zamanlı nesne tespiti yapar. FPS değeri ekranda gösterilir.

---

### Model Tanılama (`o.py`)

TFLite model yapısını incelemek için:

```bash
python o.py
```

Giriş/çıkış tensörlerinin şekil ve veri tiplerini listeler.

---

## Ağ Mimarisi

```
[ESP32-CAM] --WiFi--> [HTTP :81/stream] --MJPEG--> [Python (PC)]
                                                        |
                                               InsightFace / TFLite
                                                        |
                                               OpenCV ekran çıktısı
```

- **ESP32 stream:** `http://<IP>:81/stream`
- **Web arayüzü:** `http://<IP>` (tarayıcıdan erişilebilir)
- **Protokol:** HTTP Multipart MJPEG

---

## Notlar

- ESP32, kamera verisi için RGB565 formatı kullanır (JPEG değil); bu yüz tespiti algoritmalarıyla uyumludur.
- PSRAM mevcut değilse çözünürlük otomatik olarak 240×240'a düşer.
- WiFi bilgileri firmware içinde sabit kodludur; güvenlik amacıyla paylaşmadan önce silinmesi önerilir.
