from ultralytics import YOLO
import torch
import shutil
import os

# GPU Bilgilerini Kontrol Et
print("=" * 60)
print("🚀 AntAgri-Guard YOLO26s - DISK TASARRUF MODU (Low Disk Space)")
print("=" * 60)

# C Sürücüsündeki Boş Alanı Kontrol Et
total, used, free = shutil.disk_usage("C:\\")
print(f"📂 C: Sürücüsü Boş Alan: {free / (1024**3):.2f} GB")
if (free / (1024**3)) < 10:
    print("⚠️ UYARI: Disk alanınız 10 GB'ın altında! Gereksiz dosyaları silmeniz önerilir.")
print("=" * 60)

# YOLO26 Small modelini yükle
model = YOLO('yolo26s.pt') 

if __name__ == '__main__':
    # Önceki eğitimlerden kalan gereksiz cache dosyalarını temizleyelim (Opsiyonel)
    if os.path.exists('runs/detect/Akdeniz_Uni'):
        print("ℹ️ Bilgi: Aynı proje isminde eski dosyalar bulundu. Üzerine yazılacak.")

    model.train(
        # === TEMEL AYARLAR ===
        data='dataset_augmented/data.yaml',
        epochs=60,                    # 60 Epoch
        imgsz=640,                    
        batch=8,                      # 6GB VRAM için ideal
        device=0,                     
        
        # === 💾 DISK TASARRUF AYARLARI (KRİTİK) ===
        save=True,                    # Sadece en son ve en iyi modeli kaydet
        save_period=-1,               # Asla periyodik kayıt yapma (Her 10 epoch'ta kayıt yok!)
        save_txt=False,               # Etiketleri txt olarak kaydetme
        save_conf=False,              # Conf değerlerini kaydetme
        save_json=False,              # JSON kaydetme
        save_crop=False,              # Kırpılmış görselleri kaydetme
        plots=True,                   # Grafikleri (confusion matrix vb.) kaydet (Bunlar az yer kaplar, kalsın)
        
        # Proje Klasörü
        project='Akdeniz_Uni',
        name='AntAgri_Guard_LowDisk', # İsmi değiştirdim karışmasın
        exist_ok=True,                # Klasör varsa hata verme, içine yaz
        
        # === OPTİMİZASYON ===
        optimizer='AdamW',            
        lr0=0.001,                    
        lrf=0.01,                     
        momentum=0.937,               
        weight_decay=0.0005,          
        warmup_epochs=3.0,            
        warmup_momentum=0.8,          
        
        # === DATA AUGMENTATION ===
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        shear=2.0, perspective=0.0,
        flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.1,
        copy_paste=0.05,
        
        # === LOSS ===
        box=7.5, cls=0.5, dfl=1.5,
        
        # === PERFORMANS (VRAM Dostu) ===
        workers=4,                    # 6 yerine 4 yaptım (Biraz daha güvenli)
        cache=False,                  # Disk cache yok (RAM ve Disk tasarrufu)
        amp=True,                     
        close_mosaic=10,              
        rect=False,                   
        
        # === DİĞER ===
        val=True,                     
        patience=50,                  
        verbose=True,                 
    )
    
    print("\n" + "=" * 60)
    print("✅ EĞİTİM TAMAMLANDI!")
    print("ℹ️ İPUCU: Eğitim bittikten sonra 'optimizer.pt' dosyasını silersen ~300MB yer açılır.")
    print("=" * 60)