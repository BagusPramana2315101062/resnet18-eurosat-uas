# ResNet18 EuroSAT UAS Machine Learning

Project ini merupakan implementasi model ResNet18 berbasis transfer learning untuk klasifikasi tutupan lahan pada citra satelit Sentinel-2 menggunakan dataset EuroSAT RGB. Project ini dibuat sebagai tugas UAS mata kuliah Machine Learning dengan fokus pada penerapan Convolutional Neural Network (CNN), transfer learning, preprocessing citra, training model, evaluasi performa, dan analisis kesalahan klasifikasi.

## Studi Kasus

Studi kasus pada project ini adalah klasifikasi tutupan lahan atau land use-land cover berbasis citra satelit. Model digunakan untuk mengenali jenis permukaan lahan berdasarkan citra RGB dari dataset EuroSAT.

## Dataset

Dataset yang digunakan adalah EuroSAT RGB. Dataset ini terdiri atas 27.000 citra RGB dengan ukuran asli 64 x 64 piksel dan memiliki 10 kelas tutupan lahan.

Kelas pada dataset EuroSAT RGB:

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

Dataset tidak disertakan dalam repository karena ukuran file cukup besar. Folder dataset dikecualikan melalui file .gitignore.

## Model

Model yang digunakan adalah ResNet18 pretrained ImageNet. ResNet18 dipilih karena memiliki residual connection yang membantu proses pelatihan jaringan CNN menjadi lebih stabil. Pada project ini, layer fully connected terakhir dimodifikasi dari output 1000 kelas ImageNet menjadi 10 kelas sesuai jumlah kelas pada dataset EuroSAT.

Perubahan utama model:

- Model dasar: ResNet18 pretrained ImageNet
- Input model: 224 x 224 x 3
- Output awal ImageNet: 1000 kelas
- Output baru EuroSAT: 10 kelas
- Fully connected layer akhir: 512 fitur ke 10 kelas

## Preprocessing

Preprocessing dilakukan agar citra EuroSAT sesuai dengan format input model ResNet18 pretrained. Citra yang semula berukuran 64 x 64 x 3 di-resize menjadi 224 x 224 x 3. Resize tidak dimaksudkan untuk menambah detail citra, tetapi untuk menyesuaikan dimensi input dengan model pretrained.

Tahapan preprocessing:

1. Membaca citra berdasarkan folder kelas.
2. Membagi dataset menjadi train, validation, dan test.
3. Melakukan resize citra menjadi 224 x 224 piksel.
4. Mengubah citra menjadi tensor.
5. Melakukan normalisasi menggunakan mean dan standard deviation ImageNet.
6. Membuat DataLoader untuk proses training dan evaluasi.

## Training

Training dilakukan menggunakan PyTorch dengan dukungan CUDA/GPU jika tersedia. Optimizer yang digunakan adalah Adam. Loss function yang digunakan adalah CrossEntropyLoss karena kasus yang dikerjakan merupakan klasifikasi multi-kelas.

Konfigurasi training:

- Framework: PyTorch dan torchvision
- Model: ResNet18 pretrained ImageNet
- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Scheduler: ReduceLROnPlateau
- Early stopping: aktif
- Batch size: 32
- Epoch maksimum: 30

## Evaluasi

Evaluasi model dilakukan menggunakan beberapa metrik agar performa model tidak hanya dilihat dari accuracy. Metrik evaluasi yang digunakan meliputi:

- Accuracy
- Precision
- Recall
- F1-score
- Macro average
- Weighted average
- Confusion matrix

Confusion matrix digunakan untuk melihat kelas yang berhasil diklasifikasikan dengan benar dan kelas yang masih sering tertukar.

## Struktur Folder

Struktur folder project:

resnet18-eurosat-uas/

- src/
  - check_setup.py
  - check_dataset.py
  - create_splits.py
  - train_resnet18.py
  - evaluate_resnet18.py
  - analyze_errors.py
  - model_summary.py

- outputs/
  - accuracy_plot.png
  - loss_plot.png
  - classification_report.txt
  - confusion_matrix.png
  - sample_predictions.png
  - model_summary.txt
  - training_history.csv

- paper/
  - makalah_resnet18_eurosat.docx

- requirements.txt
- .gitignore
- README.md

## Isi Folder src

Folder src berisi kode utama project.

Penjelasan file:

- check_setup.py: mengecek library dan perangkat yang digunakan.
- check_dataset.py: mengecek struktur dataset dan jumlah data.
- create_splits.py: membagi dataset menjadi train, validation, dan test.
- train_resnet18.py: melakukan training model ResNet18.
- evaluate_resnet18.py: mengevaluasi model pada data test.
- analyze_errors.py: menganalisis kesalahan klasifikasi.
- model_summary.py: menampilkan ringkasan arsitektur dan jumlah parameter model.

## Isi Folder outputs

Folder outputs berisi hasil eksperimen dan evaluasi model.

File output:

- accuracy_plot.png: grafik training accuracy dan validation accuracy.
- loss_plot.png: grafik training loss dan validation loss.
- classification_report.txt: hasil precision, recall, F1-score, dan support setiap kelas.
- confusion_matrix.png: visualisasi confusion matrix.
- sample_predictions.png: contoh hasil prediksi model.
- model_summary.txt: ringkasan model dan jumlah parameter.
- training_history.csv: riwayat training setiap epoch.

## Cara Menjalankan Project

Install dependency:

pip install -r requirements.txt

Cek setup:

python src/check_setup.py

Cek dataset:

python src/check_dataset.py

Buat split dataset:

python src/create_splits.py

Training model:

python src/train_resnet18.py

Evaluasi model:

python src/evaluate_resnet18.py

Analisis kesalahan klasifikasi:

python src/analyze_errors.py

Ringkasan model:

python src/model_summary.py

## Hasil Project

Hasil eksperimen disimpan pada folder outputs. Berdasarkan hasil evaluasi, model ResNet18 berbasis transfer learning mampu melakukan klasifikasi tutupan lahan pada dataset EuroSAT RGB dengan performa tinggi. Evaluasi dilakukan menggunakan accuracy, precision, recall, F1-score, dan confusion matrix.

## Catatan

Dataset dan model hasil training berukuran besar sehingga tidak disertakan dalam repository. Folder dataset, models, file .pth, environment virtual, dan cache Python telah dikecualikan melalui .gitignore.

## Keterbatasan Project

Project ini memiliki beberapa keterbatasan:

1. Dataset EuroSAT berasal dari wilayah Eropa sehingga hasil model tidak dapat langsung digeneralisasikan ke semua wilayah geografis.
2. Project hanya menggunakan citra RGB dan belum memanfaatkan seluruh band multispektral Sentinel-2.
3. Resize dari 64 x 64 ke 224 x 224 tidak menambah informasi visual baru, tetapi hanya menyesuaikan format input dengan model pretrained.
4. Project hanya menggunakan satu model utama, yaitu ResNet18, sehingga belum dilakukan perbandingan dengan arsitektur CNN lain.

## Referensi

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing.

Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization.

Naushad, R., Kaur, T., & Ghaderpour, E. (2021). Deep transfer learning for land use and land cover classification: A comparative study. Sensors, 21(23), 8083.

PyTorch. ReduceLROnPlateau documentation.

Torchvision. ResNet18 model documentation.

## Author

Nama: Bagus Pramana
NIM: 2315101062
Project: UAS Machine Learning
Topik: ResNet18 untuk Klasifikasi Citra EuroSAT
