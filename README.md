# UAS SDPM — Prediksi Kegagalan Proses Manufaktur (SECOM)

## Ringkasan
Proyek klasifikasi kegagalan proses manufaktur menggunakan dataset SECOM dari UCI. Target: `y=1` fail dan `y=0` pass. Notebook menjalankan EDA, preprocessing, baseline ML, ANN/MLP, Autoencoder, GRU, eksperimen, evaluasi, analisis keputusan bisnis, cybersecurity, dan responsible AI.

## Struktur
```text
.
├── README.md
├── requirements.txt
├── notebooks/uas_sdpm.ipynb
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── training.py
│   └── evaluation.py
├── outputs/metrics/
│   ├── model_comparison_validation.csv
│   └── experiment_log_summary.csv
├── models/                 # bobot/checkpoint belum disertakan
├── dashboard/              # workbook dashboard
├── report/                 # laporan
└── presentation/           # slide
```

## Dataset
UCI SECOM: https://archive.ics.uci.edu/ml/machine-learning-databases/secom/
Berkas `secom.data` dan `secom_labels.data` diunduh saat notebook dijalankan. Jangan commit dataset jika kebijakan/lisensi atau ukuran tidak mengizinkan. Notebook mencatat lisensi CC BY 4.0; verifikasi kembali halaman sumber sebelum redistribusi.

## Metode
- Split kronologis 70% train, 15% validation, 15% test.
- Preprocessing dipelajari pada train: buang fitur missing >40%, imputasi median, buang fitur konstan, standardisasi, clipping ±5.
- Model: Logistic Regression, Random Forest, MLP, Autoencoder, GRU.
- Metrik utama: PR-AUC karena target fail minoritas; juga ROC-AUC, F1, precision, recall.
- Seed utama 42.

## Cara menjalankan
1. Buat environment Python 3.10–3.13.
2. `pip install -r requirements.txt`
3. Buka `notebooks/uas_sdpm.ipynb` di Jupyter/Google Colab.
4. Jalankan sel dari atas ke bawah. Notebook mengunduh dataset UCI; koneksi internet diperlukan.
5. Hasil tabel dan grafik disimpan di `outputs/`.

## Hasil ringkas (validasi)
| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.073 | 0.482 |
| MLP | 0.071 | 0.479 |
| Autoencoder | 0.141 | 0.603 |
| GRU | 0.091 | 0.533 |

Tahap evaluasi akhir notebook memilih Logistic Regression (karena `stage4_config.json` tidak ditemukan, kode memakai fallback LogReg). Pada test: PR-AUC 0.074; CI 95% 0.035–0.171; prevalensi fail 0.038. Bukti model dikategorikan lemah, sehingga hanya direkomendasikan untuk shadow mode/pengujian terbatas.

## Artefak model
Notebook memiliki kode untuk menyimpan `models/mlp.pt`, `models/autoencoder.pt`, `models/gru.pt`, dan `models/logreg.joblib` jika objek model tersedia di sesi. File bobot aktual tidak tersedia pada paket yang diberikan ini; jalankan ulang notebook dan sel penyimpanan untuk membuat artefak. Jangan mengklaim file model sudah tersedia sebelum file tersebut benar-benar dibuat.

Contoh pemuatan:
```python
import joblib
from src.models import MLP
import torch

# Logistic Regression
model = joblib.load("models/logreg.joblib")

# MLP: arsitektur harus sama dengan saat training
mlp = MLP(d_in=440, hidden=(64, 32), p_drop=0.3, act="relu")
mlp.load_state_dict(torch.load("models/mlp.pt", map_location="cpu"))
mlp.eval()
```

## Keterbatasan
Dataset memiliki fitur sensor anonim tanpa satuan/identitas proses yang rinci; label fail sedikit; validasi dan test hanya berisi sedikit kejadian fail. Kinerja test masih lemah dan hasil simulasi biaya menggunakan asumsi, bukan biaya aktual pabrik. Tidak boleh dipakai untuk keputusan hold/release lot otomatis.

## Referensi
- UCI Machine Learning Repository. SECOM dataset. https://archive.ics.uci.edu/dataset/179/secom
- Dokumentasi scikit-learn: https://scikit-learn.org/stable/
- Dokumentasi PyTorch: https://pytorch.org/docs/stable/
