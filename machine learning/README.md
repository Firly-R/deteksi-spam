# Prototipe Deteksi Spam Chat (Naive Bayes & TF-IDF)

Prototipe deteksi spam chat bahasa Indonesia berbasis Machine Learning menggunakan algoritma **Multinomial Naive Bayes** dan pembobotan kata **TF-IDF (Term Frequency - Inverse Document Frequency)**.

---

## 📁 Struktur Berkas

- [dataset.csv](file:///d:/machine%20learning/dataset.csv): Dataset contoh chat berbahasa Indonesia (50 data seimbang: 25 Spam, 25 Bukan Spam).
- [ml.ipynb](file:///d:/machine%20learning/ml.ipynb): Jupyter Notebook terstruktur per fitur dan tahapan pipeline ML.
- [ml.py](file:///d:/machine%20learning/ml.py): Skrip utama yang langsung menjalankan mode uji chat interaktif.
- [confusion_matrix.png](file:///d:/machine%20learning/confusion_matrix.png): Grafik visualisasi performa klasifikasi model.
- `model_naive_bayes.joblib` & `vectorizer_tfidf.joblib`: File model tersimpan hasil pelatihan.

---

## 🚀 Cara Menjalankan

Cukup jalankan satu perintah:

```powershell
python ml.py
```

Program akan langsung memuat model dan meminta Anda mengetikkan chat untuk diuji:

```text
============================================================
      PROTOTIPE DETEKSI SPAM CHAT (NAIVE BAYES & TF-IDF)
============================================================
Ketik pesan chat apa saja untuk diuji.
Ketik 'exit' atau 'keluar' untuk mengakhiri program.

Masukkan Chat > 
```

### Opsi Perintah Tambahan

- **Uji langsung satu kalimat tanpa masuk interaktif**:
  ```powershell
  python ml.py "Selamat anda menang undian 100jt klik link ini"
  python ml.py "minang ebew"
  ```
- **Paksa latih ulang model secara manual**:
  ```powershell
  python ml.py --train
  ```

---

## 🛡️ Fitur Cerdas
- **Out-of-Vocabulary (OOV) Protection**: Jika pesan berisi kata-kata yang sama sekali belum ada di dataset (seperti kata gaul atau kata acak baru), sistem **tidak akan langsung menuduh spam**, melainkan menandainya sebagai pesan normal.
- **Confidence Threshold**: Skor spam harus minimal **60%** untuk divonis sebagai `SPAM`.
