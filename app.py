import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from super_image import EdsrModel, ImageLoader
import os

# === 1. AYARLAR VE MODELLER ===
print("Sistem Başlatılıyor... Modeller Yükleniyor...")

# Yollar (Senin sistemine göre)
yolo_path = os.getenv('YOLO_MODEL_PATH', r'runs\detect\Akdeniz_Uni\AntAgri_Guard_v26s\weights\best.pt')

# Cihaz Ayarları
device_cpu = torch.device('cpu') # GAN için
# YOLO için GPU varsa kullan, yoksa CPU
device_yolo = 0 if torch.cuda.is_available() else 'cpu' 

# --- MODEL YÜKLEME ---
# 1. GAN Modeli (CPU)
gan_model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=2).to(device_cpu)
if hasattr(gan_model, 'module'): gan_model = gan_model.module
gan_model.eval()

# 2. YOLO Modeli (GPU)
yolo_model = YOLO(yolo_path)

# === 2. GÖRÜNTÜ İŞLEME FONKSİYONU (GELİŞTİRİLMİŞ) ===
def process_pipeline(image, use_gan, conf_threshold, iou_threshold):
    """
    Gradio arayüzünden gelen görüntüyü işler.
    image: Gradio'dan gelen numpy array
    use_gan: True/False (Checkbox durumu)
    conf_threshold: Confidence threshold (0.0 - 1.0)
    iou_threshold: IOU/NMS threshold (0.0 - 1.0)
    """
    if image is None:
        return None, "Lütfen bir resim yükleyin.", ""

    # Rapor metni oluşturacağız
    log_text = "🔎 ANALİZ RAPORU (ID: 20230808021)\n"
    log_text += "-" * 50 + "\n"
    log_text += f"⚙️ Confidence Threshold: {conf_threshold:.0%}\n"
    log_text += f"⚙️ Overlap (IOU) Threshold: {iou_threshold:.0%}\n"
    log_text += "-" * 50 + "\n"

    # --- ADIM 1: GAN İYİLEŞTİRME (OPSİYONEL) ---
    processed_img = image.copy()
    
    if use_gan:
        log_text += "✅ [ÖN İŞLEME] GAN Modeli Aktif Edildi.\n"
        log_text += "   -> Görüntü netleştiriliyor (EDSR x2)...\n"
        
        # Numpy -> PIL Dönüşümü
        pil_img = Image.fromarray(processed_img).convert('RGB')
        inputs = ImageLoader.load_image(pil_img).to(device_cpu)
        
        with torch.no_grad():
            preds = gan_model(inputs)
        
        # GAN çıktısını geri Numpy/OpenCV formatına çevir
        ImageLoader.save_image(preds, "temp_gradio.jpg")
        processed_img = cv2.imread("temp_gradio.jpg")
        processed_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB) # Gradio RGB sever
    else:
        log_text += "❌ [ÖN İŞLEME] GAN Devre Dışı (Ham Görüntü).\n"

    # --- ADIM 2: YOLO26s TEŞHİS (THRESHOLD'LARLA) ---
    log_text += "🚀 [TEŞHİS] YOLO26s Analizi Başlıyor...\n"
    
    # YOLO tahmini - confidence ve iou threshold'ları kullan
    results = yolo_model.predict(
        processed_img, 
        conf=conf_threshold,  # Kullanıcı tarafından ayarlanan confidence
        iou=iou_threshold,    # Kullanıcı tarafından ayarlanan IOU/NMS
        imgsz=640, 
        device=device_yolo
    )
    
    # Sonuçları çiz
    annotated_img = results[0].plot()
    
    # Tespitleri rapora ekle
    detection_count = len(results[0].boxes)
    log_text += f"   -> Tespit Edilen Nesne Sayısı: {detection_count}\n"
    
    # JSON formatında detaylı bilgi
    json_output = "{\n  \"predictions\": [\n"
    
    if detection_count > 0:
        names = yolo_model.names
        for idx, box in enumerate(results[0].boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            log_text += f"   • {class_name} (Güven: %{conf*100:.1f})\n"
            
            # Sağlıklı/Hasta yorumu
            if "healthy" in class_name.lower():
                log_text += "     (Durum: SAĞLIKLI 🟢)\n"
            else:
                log_text += "     (Durum: HASTALIK TESPİT EDİLDİ 🔴 - Müdahale Gerekli)\n"
            
            # JSON çıktısı
            json_output += "    {\n"
            json_output += f"      \"x\": {int(x1)},\n"
            json_output += f"      \"y\": {int(y1)},\n"
            json_output += f"      \"width\": {int(x2-x1)},\n"
            json_output += f"      \"height\": {int(y2-y1)},\n"
            json_output += f"      \"confidence\": {conf:.3f},\n"
            json_output += f"      \"class\": \"{class_name}\",\n"
            json_output += f"      \"class_id\": {cls_id},\n"
            json_output += f"      \"detection_id\": \"0d{idx:05d}\"\n"
            json_output += "    }" + (",\n" if idx < detection_count - 1 else "\n")
    else:
        log_text += "   -> Herhangi bir hastalık veya yaprak tespit edilemedi.\n"
    
    json_output += "  ]\n}"
    
    log_text += f"\n📊 Tespit Sonucu: {detection_count} object detected\n"

    return annotated_img, log_text, json_output

# === 3. GRADIO ARAYÜZ TASARIMI (GELİŞTİRİLMİŞ) ===
# Tarım temasına uygun "Soft" tema ve Yeşil renk paleti
theme = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="emerald",
    font=[gr.themes.GoogleFont("Poppins"), "ui-sans-serif", "system-ui", "sans-serif"]
)

with gr.Blocks(theme=theme, title="AntAgri-Guard") as demo:
    
    # --- BAŞLIK ALANI ---
    with gr.Row():
        gr.Markdown(
            """
            # 🌿 AntAgri-Guard: Akıllı Bitki Koruma Asistanı
            ### 🎓 Akdeniz Üniversitesi - Bilgisayar Mühendisliği
            **Geliştirici:** Yasin Taha İnal | **Öğrenci No:** 20230808021 | **Teknoloji:** YOLO26s + GAN (EDSR)
            """
        )
    
    gr.Markdown("---") # Ayırıcı çizgi

    # --- ANA KONTROL PANELİ ---
    with gr.Row():
        # SOL KOLON: Girdi
        with gr.Column(scale=1):
            gr.Markdown("### 📸 Tarladan Gelen Fotoğraf")
            input_image = gr.Image(show_label=False, type="numpy")
            
            with gr.Group():
                gr.Markdown("### ⚙️ Ayarlar")
                gan_checkbox = gr.Checkbox(
                    label="Görüntü İyileştirme (GAN) Aktif Et", 
                    value=True, 
                    info="Düşük kaliteli fotoğrafları yapay zeka ile netleştirir."
                )
            
            analyze_btn = gr.Button("🔍 Analizi Başlat", variant="primary", size="lg")

        # SAĞ KOLON: Çıktı
        with gr.Column(scale=1):
            gr.Markdown("### 🎯 AntAgri-Guard Teşhisi")
            output_image = gr.Image(show_label=False)
            
            # THRESHOLD KONTROL PANELİ
            with gr.Group():
                gr.Markdown("### 🎚️ Tespit Parametreleri")
                
                # Confidence Threshold Slider
                conf_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.53,  # Varsayılan %53
                    step=0.01,
                    label="Confidence Threshold",
                    info="Minimum güven seviyesi (düşük = daha fazla tespit)"
                )
                
                # Overlap/IOU Threshold Slider
                iou_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.53,  # Varsayılan %53
                    step=0.01,
                    label="Overlap Threshold (IOU)",
                    info="Çakışan tespitleri filtreleme seviyesi"
                )
                
                # Label Display Mode (sadece görsel olarak, işlevi yok)
                gr.Dropdown(
                    choices=["Draw Confidence", "Draw Class Name", "Draw Both"],
                    value="Draw Confidence",
                    label="Label Display Mode",
                    interactive=True
                )

    # --- İKİNCİ SATIR: RAPORLAR ---
    with gr.Row():
        with gr.Column(scale=1):
            output_log = gr.Textbox(label="📋 Detaylı Sistem Raporu", lines=15)
        
        with gr.Column(scale=1):
            json_output = gr.Code(label="📊 JSON Çıktısı", language="json", lines=15)

    # --- ALT BİLGİ ---
    gr.Markdown(
        """
        <center>
        Bu proje <b>BTK Akademi</b> ve <b>Samsun Teknopark</b> akademik çalışmaları kapsamında geliştirilmiştir.<br>
        <i>Powered by Ultralytics YOLO & Super-Image EDSR</i>
        </center>
        """
    )

    # Buton Fonksiyonu
    analyze_btn.click(
        fn=process_pipeline,
        inputs=[input_image, gan_checkbox, conf_slider, iou_slider],
        outputs=[output_image, output_log, json_output]
    )
    
    # Slider'lar değiştiğinde otomatik analiz (opsiyonel)
    # Eğer gerçek zamanlı güncelleme istiyorsan bu satırları aktif et:
    
    conf_slider.change(
        fn=process_pipeline,
        inputs=[input_image, gan_checkbox, conf_slider, iou_slider],
        outputs=[output_image, output_log, json_output]
    )
    
    iou_slider.change(
        fn=process_pipeline,
        inputs=[input_image, gan_checkbox, conf_slider, iou_slider],
        outputs=[output_image, output_log, json_output]
    )
    

# Uygulamayı Başlat
if __name__ == "__main__":
    demo.launch(share=True)