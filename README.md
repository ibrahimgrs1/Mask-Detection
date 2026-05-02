Face Mask Detection API (DigiNova Staj Görevi 2)
Bu proje, DigiNova staj başvuru sürecinin ikinci aşaması için geliştirilmiştir. İlk görevde eğitilen ResNet18 tabanlı nesne tespiti modelinin, FastAPI kullanılarak bir web servisi olarak sunulmasını ve Docker üzerinde çalıştırılmasını kapsamaktadır.

🚀 Proje Özellikleri
Framework: FastAPI.

Model: PyTorch tabanlı ResNet18 mimarisi.

Konteynerleştirme: Docker ve Docker Compose.

Donanım Uyumluluğu: ARM tabanlı (Apple Silicon) cihazlarda çalışacak şekilde yapılandırılmıştır.

🛠️ Kurulum ve Çalıştırma
Projeyi yerel ortamınızda çalıştırmak için aşağıdaki adımları izleyin:

Repoyu Klonlayın:

Bash
git clone https://github.com/ibrahimgrs1/Mask-Detection.git
cd Mask-Detection
Docker Compose ile Başlatın:
Ana dizinde aşağıdaki komutu çalıştırarak servisi ayağa kaldırabilirsiniz:

Bash
docker-compose up --build
API Erişimi:
Servis çalıştıktan sonra API'ye şu adresten erişilebilir:
👉 http://localhost:7001

🧪 API Kullanımı ve Test
Etkileşimli Dokümantasyon
API'yi test etmek için tarayıcınızdan http://localhost:7001/docs#/default/predict_predict_post adresine giderek Swagger UI arayüzüne erişebilirsiniz.

Tahmin (Inference) Endpoint'i
Endpoint: POST /predict

Giriş: Bir görüntü dosyası (multipart/form-data).

Çıkış: Nesne sınıfı, güven skoru ve sınırlayıcı kutu (bbox) koordinatlarını içeren JSON yanıtı.

Örnek Yanıt Formatı:

JSON
{
  "prediction": {
    "label": "with_mask",
    "confidence": 0.9971,
    "bbox": [120, 45, 310, 240]
  }
}
📂 Proje Yapısı
Depo içeriği gereksiz dosyalardan arındırılmış olup şu yapıdadır:

app/main.py: FastAPI uygulama kodları ve model mimarisi.

app/detector.pth: Eğitilmiş modelin ağırlıkları.

Dockerfile: İmaj oluşturma talimatları.

docker-compose.yml: Servis ve port yapılandırması.

requirements.txt: Gerekli Python kütüphaneleri.
