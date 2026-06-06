from ultralytics import YOLO
import torch
import shutil

# GPU Kontrol
print("=" * 60)
print("🏎️ AntAgri-Guard TURBO MOD (30 Dakika Hedefli)")
print("=" * 60)

# YOLO26 Small modelini yükle
model = YOLO('yolo26s.pt') 

if __name__ == '__main__':
    # Önceki yarım kalan eğitimi temizle (İstersen bu satırı silip manuel silebilirsin)
    # shutil.rmtree('runs/detect/Akdeniz_Uni', ignore_errors=True)

    model.train(
        # === 🚀 HIZ AYARLARI (KRİTİK) ===
        data='dataset_augmented/data.yaml',
        epochs=30,                    # 60 yerine 30 (Yetişmesi için)
        imgsz=320,                    # 640 yerine 320 (4x Hızlanma!) ⚡
        batch=16,                     # Resim küçüldüğü için batch'i 2 katına çıkardık
        
        # === ⏱️ ZAMAN TASARRUFU ===
        val=False,                    # Her epoch'ta test yapma! (Büyük hız kazandırır)
        plots=True,                   # Grafikleri çiz (Sorun yok)
        save_period=-1,               # Ara kayıt yapma
        save=True,                    # Sadece en son modeli kaydet
        
        # Donanım
        device=0,
        workers=4,                    # CPU thread sayısı
        
        # === PROJE ===
        project='Akdeniz_Uni',
        name='AntAgri_Guard_Turbo320', # Yeni isim
        exist_ok=True,
        
        # === BASİTLEŞTİRİLMİŞ EĞİTİM (CPU Yormaz) ===
        mosaic=0.0,                   # Mozaik kapat (Hız için)
        mixup=0.0,                    # Mixup kapat (Hız için)
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, # Renk oynamalarını kapat
        
        # === OPTİMİZASYON ===
        optimizer='auto',             # Otomatik seçsin (Genelde en hızlısı)
        patience=0,                   # Erken durdurma kapalı (Zaten kısa sürecek)
        verbose=True
    )
    
    print("\n" + "=" * 60)
    print("🏁 TURBO EĞİTİM TAMAMLANDI!")
    print("=" * 60)
    
    # 🧪 EĞİTİM BİTTİKTEN SONRA TEK SEFERLİK TEST
    # Eğitim sırasında vakit kaybetmedik, şimdi sonucun ne kadar iyi olduğuna bakıyoruz.
    print("📊 Sonuçlar doğrulanıyor (Validation)...")
    metrics = model.val()
    print(f"🎯 Final mAP50: {metrics.box.map50}")
    print("=" * 60)