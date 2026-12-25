# Image Retrieval Budaya Indonesia

Aplikasi Streamlit untuk pencarian gambar budaya Indonesia menggunakan:
- Histogram HSV
- ORB (Oriented FAST and Rotated BRIEF)
- Kombinasi Histogram + ORB

## Struktur repository

```text
.
├── app.py
├── requirements.txt
└── Cultural_Dataset/
    ├── Alat_Musik/
    ├── Batik/
    ├── Pakaian_Tradisional/
    └── Rumah_Adat/
```

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Upload seluruh isi folder ini ke repository GitHub.
2. Buka https://share.streamlit.io/
3. Pilih repository, branch `main`, dan main file `app.py`.
4. Klik Deploy.

Dataset displit dengan `test_size=0.20`, `random_state=42`, dan `stratify` berdasarkan kategori, mengikuti pengaturan pada notebook penelitian.
