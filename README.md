# 🌿 AntAgri-Guard: Akıllı Bitki Koruma Asistanı

**AntAgri-Guard**, tarım sektöründe bitki hastalıklarının erken teşhisini sağlamak ve mahsul verimliliğini artırmak amacıyla geliştirilmiş, yapay zeka destekli bir görüntü işleme projesidir.

![AntAgri-Guard](https://img.shields.io/badge/AI-Plant_Protection-green) ![YOLO](https://img.shields.io/badge/YOLO-v8%20%2F%20v26s-blue) ![GAN](https://img.shields.io/badge/GAN-EDSR-purple)

## 📌 Proje Hakkında

Bu proje, **Akdeniz Üniversitesi Bilgisayar Mühendisliği** bölümünden **Yasin Taha İnal** tarafından geliştirilmiştir. BTK Akademi ve Samsun Teknopark akademik çalışmaları kapsamında desteklenmektedir.

### 🚀 Özellikler
- **Yüksek Doğruluklu Teşhis:** Özel olarak eğitilmiş YOLO modelleri kullanılarak bitki yapraklarındaki hastalıkların anında tespiti.
- **GAN İle Görüntü İyileştirme:** Düşük çözünürlüklü veya kalitesiz fotoğraflar, analiz edilmeden önce EDSR (Enhanced Deep Super-Resolution) modeli ile netleştirilir.
- **Kullanıcı Dostu Arayüz:** Gradio tabanlı, interaktif ve modern web arayüzü sayesinde kolay kullanım.
- **Detaylı Raporlama:** Tespit edilen nesne sayısı, güven skoru ve JSON formatında yapılandırılmış detaylı veri çıktısı.
- **Esnek Parametreler:** Güven eşiği (Confidence Threshold) ve IOU (Overlap Threshold) değerleri kullanıcı tarafından anlık olarak değiştirilebilir.

## 🛠️ Kurulum ve Çalıştırma

1. **Repoyu Klonlayın:**
   ```bash
   git clone https://github.com/kullaniciadi/AntAgri-Guard.git
   cd AntAgri-Guard
   ```

2. **Gerekli Kütüphaneleri Yükleyin:**
   Sanal ortam (virtual environment) oluşturmanız önerilir.
   ```bash
   pip install -r requirements.txt
   ```

3. **Ortam Değişkenlerini Ayarlayın:**
   Projeyi çalıştırmak için gerekli olan yolları belirlemek amacıyla `.env.example` dosyasını kopyalayarak `.env` isimli yeni bir dosya oluşturun ve içerisindeki değerleri kendi sisteminize göre güncelleyin.
   ```bash
   cp .env.example .env
   ```

4. **Uygulamayı Başlatın:**
   ```bash
   python app.py
   ```
   Uygulama başarıyla başlatıldığında, tarayıcınızda verilen `http://127.0.0.1:7860/` adresi üzerinden arayüze erişebilirsiniz.

## 📂 Proje Yapısı

- `app.py`: Gradio arayüzünü ve ana tespit pipeline'ını (GAN + YOLO) içeren çalıştırılabilir dosya.
- `dataset_augmentation.py`: Veri setini çoğaltmak (augmentation) için kullanılan script.
- `demo.py`, `final_demo.py`, `pipeline_demo.py`: Model testleri ve demo senaryoları.
- `train.py`, `train2.py`: YOLO modelini eğitmek için kullanılan scriptler.
- `requirements.txt`: Projenin bağımlılıkları.

## 🔒 Güvenlik

Proje içerisinde yer alan şifre, API anahtarı veya kişisel dosya yolları `.gitignore` kullanılarak GitHub'a yüklenmesi engellenmiştir. Lütfen kendi gizli verilerinizi `.env` dosyası içerisinde saklayınız.

## 👨‍💻 Geliştirici

- **İsim:** Yasin Taha İnal
- **Bölüm:** Akdeniz Üniversitesi - Bilgisayar Mühendisliği

---
*Powered by Ultralytics YOLO & Super-Image EDSR*
