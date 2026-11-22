import os
import re
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FILE_DATASET = 'dataset.csv'
FILE_MODEL = 'model_naive_bayes.joblib'
FILE_VEC = 'vectorizer_tfidf.joblib'
FILE_CM_IMG = 'confusion_matrix.png'

# ==========================================
# 1. TEXT PREPROCESSING
# ==========================================
def bersihkan_teks(teks):
    """
    Membersihkan teks dari URL, angka, tanda baca, dan whitespace berlebih.
    Mengubah teks menjadi huruf kecil (case folding).
    """
    if not isinstance(teks, str):
        return ""
    teks = teks.lower()
    # Hapus URL
    teks = re.sub(r'https?://\S+|www\.\S+|bit\.ly/\S+', '', teks)
    # Hapus angka
    teks = re.sub(r'\d+', '', teks)
    # Hapus karakter selain huruf dan spasi
    teks = re.sub(r'[^a-z\s]', '', teks)
    # Hapus spasi berlebih
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

# ==========================================
# 2. PELATIHAN & EVALUASI MODEL
# ==========================================
def latih_model(tampilkan_grafik=False):
    """
    Membaca dataset.csv, melatih model Naive Bayes dengan TF-IDF,
    menampilkan metrik evaluasi, dan menyimpan model ke file .joblib.
    """
    if not os.path.exists(FILE_DATASET):
        print(f"[ERROR] File '{FILE_DATASET}' tidak ditemukan! Buat dataset terlebih dahulu.")
        return None, None

    print("\n" + "=" * 55)
    print("      PROSES PELATIHAN MODEL (TRAINING PIPELINE)")
    print("=" * 55)

    print("[1/5] Membaca dataset...")
    df = pd.read_csv(FILE_DATASET)
    
    # Deteksi dan sesuaikan nama kolom jika berbeda
    col_map = {col.lower().strip(): col for col in df.columns}
    teks_col = col_map.get('teks') or col_map.get('text') or col_map.get('sms') or df.columns[0]
    label_col = col_map.get('label') or col_map.get('kategori') or df.columns[1]
    df = df.rename(columns={teks_col: 'teks', label_col: 'label'})

    # Normalisasi nilai label (Non_Spam / ham / bukan spam -> Bukan Spam)
    def normalisasi_label(lbl):
        s = str(lbl).lower().strip()
        if 'non' in s or 'bukan' in s or s in ['ham', '0', 'normal']:
            return 'Bukan Spam'
        return 'Spam'

    df['label'] = df['label'].apply(normalisasi_label)
    df = df.dropna(subset=['teks', 'label'])

    print(f"Total data valid: {len(df)} baris")
    print("Distribusi data:")
    for label, count in df['label'].value_counts().items():
        print(f" - {label}: {count} pesan")

    print("\n[2/5] Melakukan preprocessing teks...")
    df['teks_bersih'] = df['teks'].apply(bersihkan_teks)

    print("[3/5] Membagi data train (70%) dan test (30%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['teks_bersih'],
        df['label'],
        test_size=0.3,
        random_state=42,
        stratify=df['label']
    )
    print(f"Data latih: {len(X_train)} | Data uji: {len(X_test)}")

    print("[4/5] Ekstraksi fitur TF-IDF & Pelatihan Naive Bayes...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.5)
    model.fit(X_train_vec, y_train)

    # Simpan model dan vectorizer
    joblib.dump(model, FILE_MODEL)
    joblib.dump(vectorizer, FILE_VEC)
    print(f"Model berhasil disimpan: '{FILE_MODEL}' & '{FILE_VEC}'")

    print("\n[5/5] Evaluasi Performa Model:")
    y_pred = model.predict(X_test_vec)
    akurasi = accuracy_score(y_test, y_pred)
    print(f"-> Akurasi Data Uji: {akurasi * 100:.2f}%")
    print("\nDetail Metrik Klasifikasi:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion Matrix
    labels = ['Bukan Spam', 'Spam']
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix (Akurasi: {akurasi * 100:.1f}%)')
    plt.xlabel('Prediksi')
    plt.ylabel('Aktual (Sebenarnya)')
    plt.tight_layout()
    plt.savefig(FILE_CM_IMG, dpi=300)
    print(f"-> Gambar Confusion Matrix disimpan sebagai '{FILE_CM_IMG}'")

    if tampilkan_grafik:
        plt.show()
    plt.close()

    print("=" * 55 + "\n")
    return model, vectorizer

# ==========================================
# 3. MUAT MODEL (LOAD / AUTO-TRAIN)
# ==========================================
def muat_model():
    """
    Memuat model yang sudah ada. Jika belum pernah dilatih,
    otomatis menjalankan proses pelatihan.
    """
    if os.path.exists(FILE_MODEL) and os.path.exists(FILE_VEC):
        model = joblib.load(FILE_MODEL)
        vectorizer = joblib.load(FILE_VEC)
        return model, vectorizer
    else:
        print("[INFO] Model belum ditemukan di disk. Memulai pelatihan otomatis...")
        return latih_model()

# ==========================================
# 4. FUNGSI PREDIKSI CERDAS
# ==========================================
def deteksi_spam(pesan, model, vectorizer, ambang_batas_spam=0.60):
    """
    Mendeteksi spam dengan penanganan:
    - Out-of-Vocabulary (kata belum pernah ada di dataset)
    - Ambang batas keyakinan (threshold) agar tidak mudah memvonis spam
    """
    teks_bersih = bersihkan_teks(pesan)
    vec = vectorizer.transform([teks_bersih])

    # Cek apakah ada kata yang dikenali dalam kamus TF-IDF
    if vec.nnz == 0:
        return {
            "label": "Bukan Spam",
            "keyakinan": 100.0,
            "alasan": "Kata tidak ada di kamus dataset (dianggap pesan normal)",
            "probabilitas": {"Bukan Spam": 1.0, "Spam": 0.0}
        }

    prob = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    prob_dict = {classes[i]: float(prob[i]) for i in range(len(classes))}

    prob_spam = prob_dict.get('Spam', 0.0)
    prob_bukan_spam = prob_dict.get('Bukan Spam', 0.0)

    # Terapkan ambang batas keyakinan (threshold)
    if prob_spam >= ambang_batas_spam:
        label = "Spam"
        keyakinan = prob_spam * 100
        alasan = "Terdeteksi pola kata spam yang kuat"
    else:
        label = "Bukan Spam"
        keyakinan = prob_bukan_spam * 100
        alasan = "Pola kata aman atau indikasi spam sangat rendah"

    return {
        "label": label,
        "keyakinan": keyakinan,
        "alasan": alasan,
        "probabilitas": prob_dict
    }

# ==========================================
# 5. MODE UJI CHAT INTERAKTIF (UTAMA)
# ==========================================
def mode_uji_chat(model, vectorizer):
    print("\n" + "=" * 60)
    print("      PROTOTIPE DETEKSI SPAM CHAT (NAIVE BAYES & TF-IDF)")
    print("=" * 60)
    print("Ketik pesan chat apa saja untuk diuji.")
    print("Ketik 'exit' atau 'keluar' untuk mengakhiri program.\n")

    while True:
        try:
            pesan = input("Masukkan Chat > ").strip()
            if not pesan:
                continue
            if pesan.lower() in ['exit', 'quit', 'keluar']:
                print("Terima kasih! Program selesai.")
                break

            hasil = deteksi_spam(pesan, model, vectorizer)
            simbol = "🔴 SPAM" if hasil["label"] == "Spam" else "🟢 BUKAN SPAM"
            prob = hasil["probabilitas"]

            print("-" * 55)
            print(f"Hasil Prediksi : {simbol}")
            print(f"Tingkat Yakin  : {hasil['keyakinan']:.2f}%")
            print(f"Catatan        : {hasil['alasan']}")
            print(f"Probabilitas   : Bukan Spam ({prob.get('Bukan Spam', 0)*100:.1f}%) | Spam ({prob.get('Spam', 0)*100:.1f}%)")
            print("-" * 55 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nProgram selesai.")
            break

# ==========================================
# 6. TITIK MASUK PROGRAM
# ==========================================
def main():
    # Jika ada argumen CLI:
    if len(sys.argv) > 1:
        if sys.argv[1] == '--train':
            latih_model()
            return
        
        pesan = " ".join(sys.argv[1:])
        model, vectorizer = muat_model()
        res = deteksi_spam(pesan, model, vectorizer)
        tag = "🔴 [SPAM]" if res["label"] == "Spam" else "🟢 [BUKAN SPAM]"
        print(f"\nPesan   : \"{pesan}\"")
        print(f"Hasil   : {tag} ({res['keyakinan']:.2f}%)")
        print(f"Catatan : {res['alasan']}\n")
        return

    # Muat model (otomatis latih jika belum ada)
    model, vectorizer = muat_model()

    # Langsung jalankan mode uji chat
    mode_uji_chat(model, vectorizer)

if __name__ == '__main__':
    main()

