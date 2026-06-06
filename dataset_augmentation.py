"""
🌿 AntAgri-Guard - Dataset Augmentation & Balancing (Fixed)
============================================================
Bu script, eğitim öncesi veri setini augmente eder ve sınıfları dengeler.

Otomatik olarak dataset yapısını tespit eder!
"""

import os
import cv2
import numpy as np
import random
import shutil
from pathlib import Path
from collections import defaultdict
import albumentations as A
from tqdm import tqdm

# ============================================================
# 🔍 DATASET YAPISI TESPİTİ
# ============================================================

def detect_dataset_structure(dataset_path):
    """Dataset yapısını otomatik tespit eder"""
    
    print("=" * 60)
    print("🔍 DATASET YAPISI TESPİT EDİLİYOR...")
    print("=" * 60)
    
    dataset_path = Path(dataset_path)
    
    # Olası yapılar
    possible_structures = [
        # Yapı 1: dataset/labels/train, dataset/images/train
        {
            'images': dataset_path / 'images' / 'train',
            'labels': dataset_path / 'labels' / 'train',
            'type': 'standard'
        },
        # Yapı 2: dataset/train/labels, dataset/train/images
        {
            'images': dataset_path / 'train' / 'images',
            'labels': dataset_path / 'train' / 'labels',
            'type': 'train_subfolder'
        },
        # Yapı 3: dataset/images, dataset/labels (tek seviye)
        {
            'images': dataset_path / 'images',
            'labels': dataset_path / 'labels',
            'type': 'flat'
        },
        # Yapı 4: Direkt dataset klasörü içinde
        {
            'images': dataset_path,
            'labels': dataset_path,
            'type': 'same_folder'
        },
    ]
    
    # Hangi yapı var kontrol et
    for structure in possible_structures:
        images_path = structure['images']
        labels_path = structure['labels']
        
        # Her ikisi de var mı?
        if images_path.exists() and labels_path.exists():
            # İçinde dosya var mı?
            image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
            label_files = list(labels_path.glob('*.txt'))
            
            if len(image_files) > 0 and len(label_files) > 0:
                print(f"✅ Dataset yapısı tespit edildi: {structure['type']}")
                print(f"   📁 Images: {images_path}")
                print(f"   📁 Labels: {labels_path}")
                print(f"   📊 Görüntü sayısı: {len(image_files)}")
                print(f"   📊 Label sayısı: {len(label_files)}")
                return structure
    
    # Hiçbiri bulunamazsa
    print("❌ HATA: Dataset yapısı tespit edilemedi!")
    print("\nLütfen dataset klasörünüzü kontrol edin.")
    print("\nDesteklenen yapılar:")
    print("1. dataset/images/train + dataset/labels/train")
    print("2. dataset/train/images + dataset/train/labels")
    print("3. dataset/images + dataset/labels")
    print("4. dataset/ (görüntü ve label'lar aynı klasörde)")
    
    # Kullanıcıya mevcut yapıyı göster
    print("\n📂 Mevcut dataset klasör yapısı:")
    show_directory_tree(dataset_path, max_depth=3)
    
    return None


def show_directory_tree(path, prefix="", max_depth=2, current_depth=0):
    """Klasör yapısını gösterir"""
    if current_depth >= max_depth:
        return
    
    path = Path(path)
    if not path.exists():
        return
    
    try:
        items = sorted(list(path.iterdir()), key=lambda x: (not x.is_dir(), x.name))
        for i, item in enumerate(items[:20]):  # İlk 20 öğe
            is_last = i == len(items) - 1
            current_prefix = "└── " if is_last else "├── "
            print(f"{prefix}{current_prefix}{item.name}")
            
            if item.is_dir() and current_depth < max_depth - 1:
                next_prefix = prefix + ("    " if is_last else "│   ")
                show_directory_tree(item, next_prefix, max_depth, current_depth + 1)
    except PermissionError:
        print(f"{prefix}    [Erişim reddedildi]")


# ============================================================
# 📊 VERİ SETİ ANALİZİ
# ============================================================

def analyze_dataset(dataset_path):
    """Veri setindeki sınıf dağılımını analiz eder"""
    
    print("\n" + "=" * 60)
    print("📊 VERİ SETİ ANALİZİ BAŞLIYOR...")
    print("=" * 60)
    
    # Dataset yapısını tespit et
    structure = detect_dataset_structure(dataset_path)
    
    if structure is None:
        return None, None, None
    
    label_path = structure['labels']
    
    # Sınıf sayılarını say
    class_counts = defaultdict(int)
    total_images = 0
    
    for label_file in label_path.glob('*.txt'):
        total_images += 1
        with open(label_file, 'r') as f:
            for line in f:
                if line.strip():  # Boş satırları atla
                    class_id = int(line.split()[0])
                    class_counts[class_id] += 1
    
    # Sonuçları yazdır
    print(f"\n📁 Toplam Görüntü: {total_images}")
    print(f"🏷️  Toplam Annotation: {sum(class_counts.values())}")
    print(f"📦 Tespit Edilen Sınıf Sayısı: {len(class_counts)}")
    print("\n" + "-" * 60)
    print("SINIF DAĞILIMI:")
    print("-" * 60)
    
    # Sınıf isimlerini yükle (data.yaml'dan)
    class_names = load_class_names(dataset_path)
    
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    for class_id, count in sorted_classes:
        class_name = class_names.get(class_id, f"Class_{class_id}")
        percentage = (count / sum(class_counts.values())) * 100
        bar = "█" * int(percentage / 2)
        print(f"  [{class_id:2d}] {class_name:25s} | {count:5d} ({percentage:5.1f}%) {bar}")
    
    print("-" * 60)
    
    # Dengesizlik analizi
    max_count = max(class_counts.values())
    min_count = min(class_counts.values())
    imbalance_ratio = max_count / min_count
    
    print(f"\n⚖️  Dengesizlik Oranı: {imbalance_ratio:.2f}x")
    
    if imbalance_ratio > 10:
        print("⚠️  ÇOK DENGESİZ! Augmentation şiddetle önerilir.")
    elif imbalance_ratio > 5:
        print("⚠️  ORTA DENGESİZ. Augmentation önerilir.")
    else:
        print("✅ DENGELİ veri seti.")
    
    return class_counts, class_names, structure


def load_class_names(dataset_path):
    """data.yaml dosyasından sınıf isimlerini yükle"""
    yaml_path = Path(dataset_path) / 'data.yaml'
    class_names = {}
    
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                if 'names:' in line:
                    # names listesini bul
                    idx = lines.index(line) + 1
                    class_id = 0
                    while idx < len(lines) and lines[idx].strip().startswith('-'):
                        name = lines[idx].strip().replace('-', '').strip()
                        class_names[class_id] = name
                        class_id += 1
                        idx += 1
                    break
    
    return class_names


# ============================================================
# 🎨 AUGMENTATION PİPELINE
# ============================================================

def create_augmentation_pipeline(augmentation_level='medium'):
    """Augmentation pipeline oluşturur"""
    
    if augmentation_level == 'light':
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Rotate(limit=10, p=0.5),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    elif augmentation_level == 'medium':
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomScale(scale_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.Blur(blur_limit=3, p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    elif augmentation_level == 'heavy':
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.7),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=0.6),
            A.Rotate(limit=20, p=0.6),
            A.RandomScale(scale_limit=0.3, p=0.6),
            A.GaussNoise(var_limit=(10.0, 80.0), p=0.4),
            A.Blur(blur_limit=5, p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.4),
            A.CLAHE(clip_limit=4.0, p=0.3),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    elif augmentation_level == 'extreme':
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.5, p=0.8),
            A.HueSaturationValue(hue_shift_limit=40, sat_shift_limit=50, val_shift_limit=40, p=0.7),
            A.Rotate(limit=25, p=0.7),
            A.RandomScale(scale_limit=0.4, p=0.7),
            A.GaussNoise(var_limit=(10.0, 100.0), p=0.5),
            A.Blur(blur_limit=7, p=0.4),
            A.MotionBlur(blur_limit=7, p=0.3),
            A.RandomGamma(gamma_limit=(70, 130), p=0.5),
            A.CLAHE(clip_limit=4.0, p=0.4),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.4),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_lower=1, num_shadows_upper=2, p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    return transform


# ============================================================
# 🔄 AUGMENTATION UYGULA
# ============================================================

def augment_image(image_path, label_path, transform, num_augmentations=3):
    """Tek bir görüntüye augmentation uygula"""
    
    # Görüntüyü yükle
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Label'ı yükle
    bboxes = []
    class_labels = []
    
    try:
        with open(label_path, 'r') as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split()
                    class_id = int(parts[0])
                    bbox = [float(x) for x in parts[1:5]]
                    class_labels.append(class_id)
                    bboxes.append(bbox)
    except:
        return []
    
    # Augmentation uygula
    augmented_data = []
    
    for i in range(num_augmentations):
        try:
            transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            augmented_data.append({
                'image': cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR),
                'bboxes': transformed['bboxes'],
                'class_labels': transformed['class_labels']
            })
        except:
            # Eğer augmentation başarısız olursa orijinali kullan
            augmented_data.append({
                'image': cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                'bboxes': bboxes,
                'class_labels': class_labels
            })
    
    return augmented_data


def balance_dataset(dataset_path, output_path, target_count=None, augmentation_level='medium'):
    """Veri setini dengeler"""
    
    print("\n" + "=" * 60)
    print("🔄 VERİ SETİ DENGELEMESİ BAŞLIYOR...")
    print("=" * 60)
    
    # Analiz yap
    class_counts, class_names, structure = analyze_dataset(dataset_path)
    
    if structure is None:
        print("\n❌ Dataset yapısı tespit edilemedi. İşlem durduruluyor.")
        return
    
    # Hedef sayıyı belirle
    if target_count is None:
        target_count = int(max(class_counts.values()) * 0.8)
    
    print(f"\n🎯 Hedef: Her sınıftan en az {target_count} örnek")
    
    # Output klasörlerini oluştur (orijinal yapıya göre)
    output_path = Path(output_path)
    
    if structure['type'] == 'standard':
        output_images = output_path / 'images' / 'train'
        output_labels = output_path / 'labels' / 'train'
    elif structure['type'] == 'train_subfolder':
        output_images = output_path / 'train' / 'images'
        output_labels = output_path / 'train' / 'labels'
    else:
        output_images = output_path / 'images'
        output_labels = output_path / 'labels'
    
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    
    # Augmentation pipeline oluştur
    transform = create_augmentation_pipeline(augmentation_level)
    
    # Orijinal dosyaları kopyala
    print("\n📋 Orijinal dosyalar kopyalanıyor...")
    original_images = structure['images']
    original_labels = structure['labels']
    
    for img_file in tqdm(list(original_images.glob('*.jpg')) + list(original_images.glob('*.png'))):
        shutil.copy(img_file, output_images / img_file.name)
        
        label_file = original_labels / (img_file.stem + '.txt')
        if label_file.exists():
            shutil.copy(label_file, output_labels / label_file.name)
    
    # Her sınıf için eksik olanları tamamla
    print("\n🎨 Augmentation uygulanıyor...")
    
    # Sınıfa göre dosyaları grupla
    class_to_files = defaultdict(list)
    
    for label_file in original_labels.glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    img_file = original_images / (label_file.stem + '.jpg')
                    if not img_file.exists():
                        img_file = original_images / (label_file.stem + '.png')
                    
                    if img_file.exists():
                        class_to_files[class_id].append((img_file, label_file))
                        break
    
    # Her sınıf için augmentation yap
    for class_id, files in class_to_files.items():
        current_count = len(files)
        needed = target_count - current_count
        
        if needed <= 0:
            print(f"  ✅ Class {class_id} ({class_names.get(class_id, 'Unknown')}): Zaten yeterli ({current_count})")
            continue
        
        print(f"  🔄 Class {class_id} ({class_names.get(class_id, 'Unknown')}): {current_count} → {target_count} (+{needed})")
        
        augmented_count = 0
        
        with tqdm(total=needed, desc=f"    Class {class_id}", leave=False) as pbar:
            while augmented_count < needed:
                img_file, label_file = random.choice(files)
                batch_size = min(3, needed - augmented_count)
                augmented_data = augment_image(img_file, label_file, transform, batch_size)
                
                for i, aug_data in enumerate(augmented_data):
                    new_name = f"{img_file.stem}_aug_{class_id}_{augmented_count}_{i}"
                    cv2.imwrite(str(output_images / f"{new_name}.jpg"), aug_data['image'])
                    
                    with open(output_labels / f"{new_name}.txt", 'w') as f:
                        for bbox, cls_label in zip(aug_data['bboxes'], aug_data['class_labels']):
                            f.write(f"{cls_label} {' '.join(map(str, bbox))}\n")
                    
                    augmented_count += 1
                    pbar.update(1)
                    
                    if augmented_count >= needed:
                        break
    
    # data.yaml'ı kopyala ve düzenle
    print("\n📄 data.yaml oluşturuluyor...")
    original_yaml = Path(dataset_path) / 'data.yaml'
    if original_yaml.exists():
        shutil.copy(original_yaml, output_path / 'data.yaml')
        
        # Path'leri güncelle
        with open(output_path / 'data.yaml', 'r', encoding='utf-8') as f:
            content = f.read()
        
        content = content.replace(str(dataset_path), str(output_path))
        
        with open(output_path / 'data.yaml', 'w', encoding='utf-8') as f:
            f.write(content)
    
    print("\n" + "=" * 60)
    print("✅ VERİ SETİ DENGELEMESİ TAMAMLANDI!")
    print("=" * 60)
    print(f"📂 Yeni dataset konumu: {output_path}")
    
    # Final analiz
    analyze_dataset(output_path)


# ============================================================
# 🚀 KULLANIM
# ============================================================

if __name__ == '__main__':
    # AYARLAR
    ORIGINAL_DATASET = r'dataset'
    AUGMENTED_DATASET = r'dataset_augmented'
    AUGMENTATION_LEVEL = 'medium'
    TARGET_COUNT = None
    
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║   🌿 AntAgri-Guard Dataset Augmentation Tool            ║
    ║   Akdeniz Üniversitesi - Yasin Taha İnal               ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    # Analiz yap
    print("\n1️⃣  VERİ SETİ ANALİZİ")
    result = analyze_dataset(ORIGINAL_DATASET)
    
    if result[0] is None:
        print("\n❌ Dataset bulunamadı veya hatalı yapı!")
        print("\n💡 ÇÖZÜM:")
        print("1. ORIGINAL_DATASET yolunu kontrol et")
        print("2. Dataset klasöründe images ve labels klasörleri olmalı")
        print("3. Yukarıdaki klasör yapısını incele")
        input("\nEnter'a basarak çık...")
    else:
        print("\n" + "=" * 60)
        response = input("Augmentation işlemine başlamak istiyor musunuz? (E/H): ")
        
        if response.lower() in ['e', 'evet', 'y', 'yes']:
            print("\n2️⃣  AUGMENTATION BAŞLIYOR...")
            balance_dataset(
                dataset_path=ORIGINAL_DATASET,
                output_path=AUGMENTED_DATASET,
                target_count=TARGET_COUNT,
                augmentation_level=AUGMENTATION_LEVEL
            )
            
            print("\n" + "=" * 60)
            print("✅ TAMAMLANDI!")
            print("=" * 60)
            print(f"\n📝 SONRAKİ ADIM:")
            print(f"   Eğitim scriptinde data.yaml yolunu şuna değiştir:")
            print(f"   data='{AUGMENTED_DATASET}/data.yaml'")
            print("=" * 60)
            input("\nEnter'a basarak çık...")
        else:
            print("\n❌ İşlem iptal edildi.")