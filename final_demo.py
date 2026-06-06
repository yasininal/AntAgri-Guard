import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from super_image import EdsrModel, ImageLoader
import os

# === 1. AYARLAR (ID: 20230808021) ===
yolo_weights = r'runs\detect\Akdeniz_Uni\AntAgri_Guard_v26s\weights\best.pt'
input_img = r'dataset\test\images\2STEM_jpg.rf.e6b6fca55a2b8fd8e2da8196060aeb19.jpg'

# Cihazlar
device_cpu = torch.device('cpu')
# =================================================================

# 2. MODELLERİ HAZIRLA
print("Modeller yükleniyor (AntAgri-Guard v26s)...")
gan_model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=2).to(device_cpu)
if hasattr(gan_model, 'module'): gan_model = gan_model.module
gan_model.eval()

yolo_model = YOLO(yolo_weights)

def final_antagri_guard_run(path):
    # --- AŞAMA 1: GAN İYİLEŞTİRME ---
    print("\n[ADIM 1] GAN ile görüntü netleştiriliyor (CPU)...")
    pil_img = Image.open(path).convert('RGB')
    inputs = ImageLoader.load_image(pil_img).to(device_cpu)
    with torch.no_grad():
        preds = gan_model(inputs)
    
    # Geçici kaydet ve OpenCV formatına al
    temp_enh = "temp_enhanced.jpg"
    ImageLoader.save_image(preds, temp_enh)
    enhanced_cv2 = cv2.imread(temp_enh)

    # --- AŞAMA 2: YOLO TESHIS ---
    print("[ADIM 2] YOLO26s ile teşhis konuluyor (GPU)...")
    # RTX 3060 ile 7.3ms hızında sonuç
    results = yolo_model.predict(enhanced_cv2, conf=0.25, imgsz=640)

    # --- AŞAMA 3: GÖRSEL RAPORLAMA ---
    for r in results:
        annotated = r.plot()
        orig = cv2.imread(path)
        
        # Karşılaştırma Paneli (Yan Yana)
        orig_res = cv2.resize(orig, (640, 640))
        final_res = cv2.resize(annotated, (640, 640))
        combined = np.hstack((orig_res, final_res))
        
        # Estetik Başlıklar
        cv2.putText(combined, "HAM GIRDI (Farmer Input)", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(combined, "ANTAGRI-GUARD V26s TESHIS", (660, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("AntAgri-Guard Final Pipeline (ID: 20230808021)", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        if os.path.exists(temp_enh): os.remove(temp_enh)

if __name__ == "__main__":
    final_antagri_guard_run(input_img)