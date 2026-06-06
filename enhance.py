import torch
from super_image import EdsrModel, ImageLoader
from PIL import Image
import cv2
import numpy as np
import os

# === AYARLAR ===
# Test edilecek görüntü yolu
input_img_path = r'dataset\test\images\2STEM_jpg.rf.e6b6fca55a2b8fd8e2da8196060aeb19.jpg'
# Student ID: 20230808021
# ===============

# 1. Cihaz Ayarı (CPU üzerinde kararlı çalışma)
device = torch.device('cpu')
print(f"Sistem Hazırlanıyor: Akdeniz Üniversitesi - AntAgri-Guard")

# Modeli yükle ve DataParallel sarmalından kurtar (Hata önleyici)
model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=2).to(device)
if hasattr(model, 'module'):
    model = model.module
model.eval()

def run_blur_test(img_path):
    if not os.path.exists(img_path):
        print(f"HATA: Dosya bulunamadı -> {img_path}")
        return

    # Dosya yolları
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    dir_name = os.path.dirname(img_path)
    blur_save_path = os.path.join(dir_name, f"{base_name}_blurred_input.jpg")
    enh_save_path = os.path.join(dir_name, f"{base_name}_gan_output.jpg")

    # --- AŞAMA 1: GAUSSIAN BLUR (Kötü Çekim Simülasyonu) ---
    print("\n[Aşama 1] Fotoğrafa Gaussian Blur ekleniyor...")
    orig_cv2 = cv2.imread(img_path)
    # (15, 15) değeri bulanıklık şiddetidir, değişimi görmek için idealdir
    blurred_cv2 = cv2.GaussianBlur(orig_cv2, (15, 15), 0)
    cv2.imwrite(blur_save_path, blurred_cv2)
    print(f"✓ Bulanıklaştırılmış girdi kaydedildi: {blur_save_path}")

    # --- AŞAMA 2: GAN İLE İYİLEŞTİRME (CPU) ---
    print("[Aşama 2] GAN Modeli görüntüyü netleştiriyor...")
    # OpenCV'den PIL formatına geçiş (GAN için)
    pil_blur = Image.fromarray(cv2.cvtColor(blurred_cv2, cv2.COLOR_BGR2RGB))
    inputs = ImageLoader.load_image(pil_blur).to(device)
    
    with torch.no_grad():
        preds = model(inputs)

    # İyileştirilmiş hali kaydet
    ImageLoader.save_image(preds, enh_save_path)
    print(f"✓ GAN çıktısı kaydedildi: {enh_save_path}")

    # --- AŞAMA 3: GÖRSEL KARŞILAŞTIRMA ---
    img_blur_view = cv2.imread(blur_save_path)
    img_enh_view = cv2.imread(enh_save_path)

    # Standart boyutlandırma
    img_blur_resized = cv2.resize(img_blur_view, (500, 500))
    img_enh_resized = cv2.resize(img_enh_view, (500, 500))

    # Yan yana birleştir
    combined = np.hstack((img_blur_resized, img_enh_resized))

    # Estetik başlıklar
    cv2.line(combined, (500, 0), (500, 500), (255, 255, 255), 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, "KOTU GIRDI (Simule Edilmis)", (20, 50), font, 0.7, (0, 0, 255), 2)
    cv2.putText(combined, "GAN IYILESTIRILMIS", (520, 50), font, 0.7, (0, 255, 0), 2)

    print("\n✓ Karşılaştırma ekranı açılıyor (ID: 20230808021)")
    cv2.imshow("AntAgri-Guard Blur Test", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_blur_test(input_img_path)