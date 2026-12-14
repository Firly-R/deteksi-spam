# Prototipe Deteksi Spam Chat (Naive Bayes & TF-IDF)

Prototipe deteksi spam chat bahasa Indonesia berbasis Machine Learning menggunakan algoritma **Multinomial Naive Bayes** dan pembobotan kata **TF-IDF (Term Frequency - Inverse Document Frequency)** yang diimplementasikan secara **Pure Python** (menggunakan modul standar bawaan Python: `csv`, `math`, `re`, `json`).

---

## 📁 Struktur Berkas

- [dataset.csv](file:///d:/machine%20learning/dataset.csv): Dataset chat berbahasa Indonesia (berisi pesan Spam dan Bukan Spam).
- [ml.ipynb](file:///d:/machine%20learning/ml.ipynb): Jupyter Notebook terstruktur per fitur dan tahapan pipeline ML.
- [ml.py](file:///d:/machine%20learning/ml.py): Skrip utama yang langsung menjalankan mode uji chat interaktif.
- `model_naive_bayes.json`: File model terlatih yang tersimpan dalam format JSON.

---

## 🚀 Cara Menjalankan

### 1. Menjalankan Skrip Python (`ml.py`)
Cukup jalankan satu perintah di terminal:

```powershell
python ml.py
```

Program akan langsung memuat model dan meminta Anda mengetikkan chat untuk diuji:

```text
============================================================
      DETEKSI SPAM CHAT (NAIVE BAYES & TF-IDF)
============================================================
Ketik pesan chat untuk diuji.
Ketik 'exit' atau 'keluar' untuk mengakhiri.

Masukkan Chat > 
```

#### Opsi Perintah Tambahan
- **Uji langsung satu kalimat tanpa masuk interaktif**:
  ```powershell
  python ml.py "Selamat anda menang undian 100jt klik link ini"
  python ml.py "hei antek antek asing"
  ```
- **Paksa latih ulang model secara manual**:
  ```powershell
  python ml.py --train
  ```

### 2. Menjalankan Notebook (`ml.ipynb`)
Buka file [ml.ipynb](file:///d:/machine%20learning/ml.ipynb) di editor, lalu jalankan sel dari **Sel 1** sampai **Sel 10** menggunakan tombol **Run All** atau **Shift + Enter**.

---

## 🛡️ Fitur Cerdas
- **Out-of-Vocabulary (OOV) Protection**: Jika pesan berisi kata-kata yang sama sekali belum ada di dataset (kata asing/acak), sistem tidak akan langsung menuduh spam, melainkan menandainya sebagai pesan normal.
- **Confidence Threshold (60%)**: Skor spam harus minimal **60%** untuk divonis sebagai `SPAM`.
- **Pure Python**: Tanpa ketergantungan library pihak ketiga (`pandas`, `scikit-learn`, dll.), 100% aman dan bebas dari pemblokiran keamanan Windows (Application Control / Smart App Control).
