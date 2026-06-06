import cv2
import numpy as np
from ultralytics import YOLO
import os

# 1. Model ve Test Resmi Yolları
# Öğrenci Numaran 20230808021 ile kaydedilen YOLO26s ağırlığını kullanıyoruz
model_path = r'runs\detect\Akdeniz_Uni\AntAgri_Guard_v26s\weights\best.pt'
# Test klasöründen bir resim (Yolu kendi dosyanla kontrol et)
img_path = r'dataset\test\images\7065201-strawberry-leaf_jpg.rf.f6dcd02562ad004af0a62b9434c754df.jpg'

# Modeli Yükle (YOLO26s Small Modeli)
model = YOLO(model_path)

if not os.path.exists(img_path):
    print(f"HATA: Resim yolu hatalı! Lütfen kontrol et: {img_path}")
else:
    # 2. Orijinal Görüntüyü Oku ve Hazırla
    original_img = cv2.imread(img_path)
    original_img = cv2.resize(original_img, (640, 640)) # Karşılaştırma için standart boyut
    
    # 3. YOLO26 Tahmini (Inference)
    # NMS-free yapı sayesinde çok daha hızlı ve temiz kutucuklar
    results = model.predict(img_path, conf=0.25, imgsz=640)
    
    # 4. Tahmin Edilmiş Görüntüyü Hazırla
    for r in results:
        annotated_img = r.plot() # Kutucuklu ve etiketli görüntü
        annotated_img = cv2.resize(annotated_img, (640, 640))
        
        # 5. İki Görüntüyü Yatay Olarak Birleştir
        # Sol: Orijinal | Sağ: YOLO26s Teşhisi
        combined_view = np.hstack((original_img, annotated_img))
        
        # Estetik Ayarlar: Ayırıcı Çizgi ve Başlıklar
        h, w, _ = combined_view.shape
        cv2.line(combined_view, (w // 2, 0), (w // 2, h), (255, 255, 255), 3)
        
        # Yazıları Ekle (Akdeniz Üniversitesi Sunumu İçin)
        cv2.putText(combined_view, "ORIJINAL (Input)", (30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined_view, "ANTAGRI-GUARD V26s TESHIS", (w // 2 + 30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 6. Sonucu Ekrana Bas
        window_name = f"AntAgri-Guard v26s - Student ID: 20230808021"
        cv2.imshow(window_name, combined_view)
        
        print("Görseli kapatmak için bir tuşa basın...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()