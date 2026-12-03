# Deteksi Buah (Pisang, Manggis, Rambutan)

Aplikasi Streamlit untuk inference dua model detektor:
- **Model A**: YOLO11s (`yolo_best.pt`)
- **Model B**: Faster R-CNN ResNet50-FPN (`frcnn_best.pth`)

## Menjalankan lokal
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Letakkan `yolo_best.pt` dan `frcnn_best.pth` di folder `weights/`.
Jika file tidak ada, aplikasi mengunduhnya dari Hugging Face (`HF_REPO` di `app.py`).

## Pin versi (disarankan sebelum deploy)
```bash
pip show streamlit torch torchvision ultralytics
```
Salin nomor versinya ke `requirements.txt`, misalnya `streamlit==X.Y.Z`.

## Fitur
Upload (jpg/jpeg/png), foto webcam, webcam real-time (opsional), bounding box + nama class
+ confidence, jumlah objek per class, slider threshold, pilihan model, waktu inferensi,
tombol unduh hasil.

## Catatan
- Webcam di browser hanya jalan di `localhost` atau HTTPS.
- Real-time disarankan hanya dengan YOLO; Faster R-CNN di CPU lambat.
