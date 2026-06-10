import os
import cv2
import numpy as np
import time
import requests
from insightface.app import FaceAnalysis
from numpy.linalg import norm

# =======================
# CONFIG / AYARLAR
# =======================
ME_DIR = "me"
STREAM_URL = "http://192.168.1.42:81/stream"  # ESP32-CAM Stream Adresi
DEVICE = -1            # CPU kullanımı (GPU için 0 yapın)
MIN_FACE_SIZE = 80     # Algılanacak minimum yüz boyutu
THRESHOLD = 0.45       # Tanıma eşiği (Düşük sayı = Daha katı/güvenli)
AUTO_COUNT = 10        # Kaç adet fotoğraf çekilecek?
INTERVAL = 1.2         # İki fotoğraf arası kaç saniye beklenecek?

if not os.path.exists(ME_DIR):
    os.makedirs(ME_DIR)

# =======================
# MODEL YÜKLEME
# =======================
print("⚙️ Model yükleniyor (buffalo_l)...")
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=DEVICE, det_size=(640, 640))

# =======================
# YARDIMCI FONKSİYONLAR
# =======================
def cosine_distance(a, b):
    return float(1 - np.dot(a, b) / (norm(a) * norm(b)))

def enhance_image(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def get_largest_face(faces):
    if not faces: return None
    return sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]), reverse=True)[0]

# =======================
# 1️⃣ OTOMATİK KAYIT MODU (ESP32-CAM)
# =======================
def record_me_auto():
    print("\n📸 OTOMATİK KAYIT BAŞLADI")
    print(f"Hedef: {AUTO_COUNT} fotoğraf. Lütfen başınızı farklı açılara çevirin...")
    
    try:
        response = requests.get(STREAM_URL, stream=True, timeout=10)
        if response.status_code != 200:
            print("❌ Kamera akışına bağlanılamadı! IP adresini ve bağlantıyı kontrol edin.")
            return

        saved_count = 0
        last_save_time = time.time()
        bytes_data = b''

        for chunk in response.iter_content(chunk_size=1024):
            if saved_count >= AUTO_COUNT:
                break

            bytes_data += chunk
            a = bytes_data.find(b'\xff\xd8') # JPEG Başlangıcı
            b = bytes_data.find(b'\xff\xd9') # JPEG Bitişi

            if a != -1 and b != -1:
                jpg = bytes_data[a:b+2]
                bytes_data = bytes_data[b+2:]

                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                display_frame = frame.copy()
                current_time = time.time()
                elapsed = current_time - last_save_time
                countdown = max(0, INTERVAL - elapsed)

                # Bilgi Arayüzü
                color = (0, 255, 0) if countdown == 0 else (0, 165, 255)
                cv2.putText(display_frame, f"Kayit: {saved_count}/{AUTO_COUNT}", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.rectangle(display_frame, (20, 60), (20 + int(countdown*50), 70), color, -1)

                if elapsed >= INTERVAL:
                    filename = os.path.join(ME_DIR, f"me_{saved_count}.jpg")
                    cv2.imwrite(filename, frame)

                    display_frame = cv2.bitwise_not(display_frame)
                    saved_count += 1
                    last_save_time = current_time
                    print(f"✅ Kare {saved_count} kaydedildi.")

                cv2.imshow("Veri Toplama Modu", display_frame)
                
                # 'q' veya ESC tuşu
                key = cv2.waitKey(1)
                if key == ord('q') or key == 27:
                    break

        cv2.destroyAllWindows()
        print("✨ Kayıt işlemi tamamlandı.\n")

    except Exception as e:
        print(f"Kayıt sırasında hata oluştu: {e}")

# =======================
# 2️⃣ EMBEDDING HAZIRLAMA
# =======================
def build_me_embeddings():
    embeddings = []
    files = [os.path.join(ME_DIR, f) for f in os.listdir(ME_DIR)
             if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    if not files:
        return None

    print(f"🔄 {len(files)} görsel analiz ediliyor...")
    for path in files:
        img = cv2.imread(path)
        if img is None:
            continue
        img = enhance_image(img)
        faces = app.get(img)
        if faces:
            face = get_largest_face(faces)
            emb = face.embedding / norm(face.embedding)
            embeddings.append(emb.astype(np.float32))

    return np.stack(embeddings) if embeddings else None

# =======================
# 3️⃣ CANLI TANIMA MODU (ESP32-CAM)
# =======================
def recognize_live(me_embeddings):
    print("🟢 Canlı Tanıma Başladı! (Çıkmak için 'q' veya 'ESC')")

    try:
        response = requests.get(STREAM_URL, stream=True, timeout=10)
        if response.status_code != 200:
            print("❌ Akışa bağlanılamadı. ESP32-CAM'in açık olduğundan emin olun.")
            return

        bytes_data = b''
        for chunk in response.iter_content(chunk_size=1024):
            bytes_data += chunk
            a = bytes_data.find(b'\xff\xd8') # JPEG Başlangıcı
            b = bytes_data.find(b'\xff\xd9') # JPEG Bitişi

            if a != -1 and b != -1:
                jpg = bytes_data[a:b+2]
                bytes_data = bytes_data[b+2:]

                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)

                if frame is not None:
                    faces = app.get(frame)
                    for face in faces:
                        x1, y1, x2, y2 = map(int, face.bbox)
                        
                        # Yüz Boyutu Filtresi
                        if (x2 - x1) < MIN_FACE_SIZE: continue

                        # Tanıma
                        emb = face.embedding / norm(face.embedding)
                        dists = [cosine_distance(emb, me) for me in me_embeddings]
                        min_dist = min(dists)

                        if min_dist < THRESHOLD:
                            label, color = "Halil_Alpak", (0, 255, 0)
                        else:
                            label, color = "YABANCI", (0, 0, 255)

                        # Çizim
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.rectangle(frame, (x1, y1-30), (x2, y1), color, -1)
                        cv2.putText(frame, f"{label} ({min_dist:.2f})", (x1 + 5, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    cv2.imshow("InsightFace Tanima", frame)

                key = cv2.waitKey(1)
                if key == ord('q') or key == 27:
                    break

        cv2.destroyAllWindows()
        print("🔴 Canlı tanıma sonlandırıldı.")

    except Exception as e:
        print(f"Canlı tanıma bağlantı hatası: {e}")

# =======================
# ANA AKIŞ
# =======================
if __name__ == "__main__":
    if not os.listdir(ME_DIR):
        record_me_auto()
    else:
        print(f"ℹ️ '{ME_DIR}' klasöründe mevcut fotoğraflar bulundu.")
        answer = input("Yeni fotoğraf eklemek ister misin? (e/h): ")
        if answer.lower() == 'e':
            record_me_auto()

    print("🚀 Sistem başlatılıyor...")
    ME_EMBEDDINGS = build_me_embeddings()

    if ME_EMBEDDINGS is not None:
        recognize_live(ME_EMBEDDINGS)
    else:
        print("❌ Hata: Kayıtlı yüz bulunamadı!")