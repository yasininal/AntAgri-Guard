import cv2
import numpy as np
from ultralytics import YOLO
import os

# === AYARLAR ===
# 1. Model Yolu (Senin eğittiğin en iyi model)
model_path = r'runs\detect\Akdeniz_Uni\AntAgri_Guard_v26s\weights\best.pt'
# 2. Test Resmi Yolu (Net bir resim seç, biz onu kodla bozacağız)
img_path = r'dataset\test\images\2STEM_jpg.rf.e6b6fca55a2b8fd8e2da8196060aeb19.jpg' 
# ===============

# Modeli Yükle
print("YOLO26s Modeli Yükleniyor...")
model = YOLO(model_path)

def simulate_bad_photo(img):
    """Çiftçinin kötü/bulanık çektiği fotoğrafı simüle eder."""
    # Hafif bir bulanıklık (blur) ekliyoruz
    blurred = cv2.GaussianBlur(img, (9, 9), 0)
    return blurred

def enhance_photo(img):
    """Basit ama etkili bir keskinleştirme filtresi uygular."""
    # Bu matris, kenarları belirginleştirir (Sharpening Kernel)
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    # Filtreyi görüntüye uygula
    sharpened = cv2.filter2D(img, -1, kernel)
    return sharpened

if not os.path.exists(img_path):
    print(f"HATA: Resim yolu hatalı! {img_path}")
else:
    # 1. Orijinal (Net) Görüntüyü Oku
    original_clean = cv2.imread(img_path)
    original_clean = cv2.resize(original_clean, (400, 400)) # Paneller için küçültelim

    # 2. AŞAMA 1: Kötü Fotoğraf Simülasyonu (GİRDİ)
    bad_input_img = simulate_bad_photo(original_clean)

    # 3. AŞAMA 2: Görüntü İyileştirme (ÖN İŞLEME)
    enhanced_img = enhance_photo(bad_input_img)

    # 4. AŞAMA 3: YOLO26s Teşhisi (YAPAY ZEKA)
    # Not: Teşhisi İYİLEŞTİRİLMİŞ görüntü üzerinde yapıyoruz
    results = model.predict(enhanced_img, conf=0.25, imgsz=400, verbose=False)
    annotated_img = results[0].plot()
    annotated_img = cv2.resize(annotated_img, (400, 400))

    # 5. GÖRSELLEŞTİRME: Üç paneli yan yana koy
    # Sol: Kötü Girdi | Orta: İyileştirilmiş | Sağ: Teşhis
    combined_pipeline = np.hstack((bad_input_img, enhanced_img, annotated_img))
    
    # Başlıkları Ekle
    h, w, _ = combined_pipeline.shape
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined_pipeline, "1. KOTU GIRDI (Bulanik)", (20, 40), font, 0.7, (0, 0, 255), 2)
    cv2.putText(combined_pipeline, "2. IYILESTIRME (Netlestirme)", (420, 40), font, 0.7, (255, 255, 0), 2)
    cv2.putText(combined_pipeline, "3. YOLO26s TESHIS", (820, 40), font, 0.7, (0, 255, 0), 2)

    # Ayırıcı çizgiler
    cv2.line(combined_pipeline, (400, 0), (400, h), (255, 255, 255), 2)
    cv2.line(combined_pipeline, (800, 0), (800, h), (255, 255, 255), 2)

    # Sonucu Göster
    print("\nPipeline demosu açılıyor...")
    cv2.imshow("AntAgri-Guard: Uctan Uca Teshis Hattı", combined_pipeline)
    cv2.waitKey(0)
    cv2.destroyAllWindows()