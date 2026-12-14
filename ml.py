import os
import re
import sys
import csv
import math
import json
import random
from collections import Counter

FILE_DATASET = 'dataset.csv'
FILE_MODEL = 'model_naive_bayes.json'

# ==========================================
# 1. PREPROCESSING TEKS
# ==========================================
def bersihkan_teks(teks):
    """
    Membersihkan teks dari URL, angka, karakter khusus, dan spasi berlebih.
    Mengubah teks menjadi huruf kecil (case folding).
    """
    if not isinstance(teks, str):
        return ""
    teks = teks.lower()
    teks = re.sub(r'https?://\S+|www\.\S+|bit\.ly/\S+', '', teks)  # Hapus URL
    teks = re.sub(r'\d+', '', teks)                                 # Hapus angka
    teks = re.sub(r'[^a-z\s]', '', teks)                           # Hanya sisakan huruf dan spasi
    teks = re.sub(r'\s+', ' ', teks).strip()                       # Rapikan spasi
    return teks

def ekstraksi_token(teks):
    """
    Mengambil kombinasi kata unigram dan bigram (ngram_range 1-2).
    """
    words = teks.split()
    tokens = list(words)
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]} {words[i+1]}")
    return tokens

# ==========================================
# 2. MODEL TF-IDF & MULTINOMIAL NAIVE BAYES
# ==========================================
class NaiveBayesClassifier:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.classes = ['Bukan Spam', 'Spam']
        self.priors = {}
        self.idf = {}
        self.word_log_probs = {}
        self.vocab = set()

    def fit(self, texts, labels):
        cleaned_texts = [bersihkan_teks(t) for t in texts]
        n_samples = len(texts)

        # 1. Hitung IDF (Inverse Document Frequency)
        df_count = Counter()
        for t in cleaned_texts:
            tokens = set(ekstraksi_token(t))
            for tok in tokens:
                df_count[tok] += 1

        self.idf = {tok: math.log((1.0 + n_samples) / (1.0 + cnt)) + 1.0 for tok, cnt in df_count.items()}
        self.vocab = set(self.idf.keys())
        vocab_size = len(self.vocab)

        # 2. Hitung Class Prior Probabilities
        counts_per_class = Counter(labels)
        self.priors = {c: counts_per_class[c] / n_samples for c in self.classes}

        # 3. Hitung bobot TF-IDF per kelas
        feature_weights = {c: Counter() for c in self.classes}
        total_weights = {c: 0.0 for c in self.classes}

        for t, lbl in zip(cleaned_texts, labels):
            tokens = ekstraksi_token(t)
            tok_counts = Counter(tokens)
            for tok, cnt in tok_counts.items():
                if tok in self.idf:
                    w = (1.0 + math.log(cnt)) * self.idf[tok]
                    feature_weights[lbl][tok] += w
                    total_weights[lbl] += w

        # 4. Hitung Log Likelihood dengan Laplace Smoothing
        self.word_log_probs = {c: {} for c in self.classes}
        for c in self.classes:
            denom = total_weights[c] + (self.alpha * vocab_size)
            self.word_log_probs[c]['__default__'] = math.log(self.alpha / denom)
            for tok, w in feature_weights[c].items():
                prob = (w + self.alpha) / denom
                self.word_log_probs[c][tok] = math.log(prob)

    def predict_proba(self, teks):
        cleaned = bersihkan_teks(teks)
        tokens = ekstraksi_token(cleaned)
        known_tokens = [tok for tok in tokens if tok in self.idf]

        # Proteksi OOV: jika semua kata tidak ada di kamus
        if not known_tokens:
            return {'Bukan Spam': 1.0, 'Spam': 0.0, 'oov': True}

        tok_counts = Counter(known_tokens)
        log_posteriors = {}

        for c in self.classes:
            log_p = math.log(self.priors[c])
            for tok, cnt in tok_counts.items():
                w_tf = 1.0 + math.log(cnt)
                token_log_prob = self.word_log_probs[c].get(tok, self.word_log_probs[c]['__default__'])
                log_p += w_tf * self.idf[tok] * token_log_prob
            log_posteriors[c] = log_p

        max_log = max(log_posteriors.values())
        exp_vals = {c: math.exp(log_posteriors[c] - max_log) for c in self.classes}
        sum_exp = sum(exp_vals.values())
        res = {c: exp_vals[c] / sum_exp for c in self.classes}
        res['oov'] = False
        return res

    def save(self, filepath=FILE_MODEL):
        data = {
            'alpha': self.alpha,
            'classes': self.classes,
            'priors': self.priors,
            'idf': self.idf,
            'word_log_probs': self.word_log_probs
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, filepath=FILE_MODEL):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        model = cls(alpha=data['alpha'])
        model.classes = data['classes']
        model.priors = data['priors']
        model.idf = data['idf']
        model.word_log_probs = data['word_log_probs']
        model.vocab = set(model.idf.keys())
        return model

# ==========================================
# 3. PEMUATAN DATASET
# ==========================================
def baca_dataset(filepath=FILE_DATASET):
    if not os.path.exists(filepath):
        print(f"[ERROR] File '{filepath}' tidak ditemukan!")
        return None

    with open(filepath, mode='r', encoding='utf-8') as f:
        reader = list(csv.reader(f))

    header = [c.lower().strip().replace('\ufeff', '') for c in reader[0]]
    teks_idx = 0
    label_idx = 1
    for i, col in enumerate(header):
        if col in ['teks', 'text', 'sms', 'pesan']:
            teks_idx = i
        elif col in ['label', 'kategori', 'class']:
            label_idx = i

    data = []
    for r in reader[1:]:
        if len(r) > max(teks_idx, label_idx):
            teks = r[teks_idx].strip()
            lbl = r[label_idx].lower().strip()
            if not teks or not lbl:
                continue
            if 'non' in lbl or 'bukan' in lbl or lbl in ['ham', '0', 'normal']:
                label = 'Bukan Spam'
            else:
                label = 'Spam'
            data.append((teks, label))
    return data

# ==========================================
# 4. PELATIHAN & EVALUASI
# ==========================================
def latih_model():
    data = baca_dataset()
    if not data:
        return None

    print("\n" + "=" * 55)
    print("      PROSES PELATIHAN MODEL (PURE PYTHON)")
    print("=" * 55)

    print(f"[1/4] Membaca dataset: {len(data)} baris data valid ditemukan.")
    distribusi = Counter(lbl for _, lbl in data)
    for lbl, count in distribusi.items():
        print(f" - {lbl:<10}: {count} pesan ({count/len(data)*100:.1f}%)")

    # Stratified Split 70% Train, 30% Test
    random.seed(42)
    spam_data = [d for d in data if d[1] == 'Spam']
    ham_data = [d for d in data if d[1] == 'Bukan Spam']
    random.shuffle(spam_data)
    random.shuffle(ham_data)

    n_tr_s = int(len(spam_data) * 0.7)
    n_tr_h = int(len(ham_data) * 0.7)

    train_data = spam_data[:n_tr_s] + ham_data[:n_tr_h]
    test_data = spam_data[n_tr_s:] + ham_data[n_tr_h:]

    print(f"\n[2/4] Pembagian data: Data latih ({len(train_data)}) | Data uji ({len(test_data)})")

    # Latih model
    print("[3/4] Melatih TF-IDF & Multinomial Naive Bayes...")
    model = NaiveBayesClassifier(alpha=0.5)
    model.fit([d[0] for d in train_data], [d[1] for d in train_data])

    # Simpan model
    model.save(FILE_MODEL)
    print(f"Model berhasil disimpan ke '{FILE_MODEL}'")

    # Evaluasi pada data uji
    print("\n[4/4] Evaluasi performa model pada data uji:")
    correct = 0
    cm = {'Spam': {'Spam': 0, 'Bukan Spam': 0}, 'Bukan Spam': {'Spam': 0, 'Bukan Spam': 0}}

    for teks, actual in test_data:
        prob = model.predict_proba(teks)
        pred = 'Spam' if prob.get('Spam', 0.0) >= 0.60 else 'Bukan Spam'
        if pred == actual:
            correct += 1
        cm[actual][pred] += 1

    akurasi = correct / len(test_data)
    print(f"-> Akurasi Data Uji: {akurasi * 100:.2f}%")
    print("\nConfusion Matrix:")
    print("                    Pred: Bukan Spam | Pred: Spam")
    print(f"Aktual Bukan Spam : {cm['Bukan Spam']['Bukan Spam']:>14} | {cm['Bukan Spam']['Spam']:>10}")
    print(f"Aktual Spam       : {cm['Spam']['Bukan Spam']:>14} | {cm['Spam']['Spam']:>10}")
    print("=" * 55 + "\n")
    return model

def muat_model():
    if os.path.exists(FILE_MODEL):
        return NaiveBayesClassifier.load(FILE_MODEL)
    else:
        print("[INFO] Model belum ditemukan di disk. Memulai pelatihan otomatis...")
        return latih_model()

# ==========================================
# 5. FUNGSI PREDIKSI CERDAS
# ==========================================
def deteksi_spam(pesan, model, threshold=0.60):
    prob = model.predict_proba(pesan)
    if prob.get('oov', False):
        return {
            'label': 'Bukan Spam',
            'skor': 100.0,
            'keterangan': 'Kata tidak ada di kosakata (dianggap pesan wajar)',
            'probabilitas': {'Bukan Spam': 1.0, 'Spam': 0.0}
        }

    prob_spam = prob.get('Spam', 0.0)
    prob_bukan_spam = prob.get('Bukan Spam', 0.0)

    if prob_spam >= threshold:
        label = 'Spam'
        skor = prob_spam * 100
        keterangan = f'Pola kata mengarah ke spam ({skor:.1f}%)'
    else:
        label = 'Bukan Spam'
        skor = prob_bukan_spam * 100
        keterangan = f'Skor spam di bawah ambang batas (Spam: {prob_spam*100:.1f}%)'

    return {
        'label': label,
        'skor': skor,
        'keterangan': keterangan,
        'probabilitas': {'Bukan Spam': prob_bukan_spam, 'Spam': prob_spam}
    }

# ==========================================
# 6. MODE UJI INTERAKTIF
# ==========================================
def mode_uji_chat(model):
    print("\n" + "=" * 60)
    print("      DETEKSI SPAM CHAT (NAIVE BAYES & TF-IDF)")
    print("=" * 60)
    print("Ketik pesan chat untuk diuji.")
    print("Ketik 'exit' atau 'keluar' untuk mengakhiri.\n")

    while True:
        try:
            pesan = input("Masukkan Chat > ").strip()
            if not pesan:
                continue
            if pesan.lower() in ['exit', 'quit', 'keluar']:
                print("Program selesai.")
                break

            hasil = deteksi_spam(pesan, model)
            tag = "[SPAM]" if hasil['label'] == 'Spam' else "[BUKAN SPAM]"

            print("-" * 55)
            print(f"Hasil Prediksi : {tag}")
            print(f"Tingkat Yakin  : {hasil['skor']:.2f}%")
            print(f"Keterangan     : {hasil['keterangan']}")
            print("-" * 55 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nProgram selesai.")
            break

def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == '--train':
            latih_model()
            return
        pesan = " ".join(sys.argv[1:])
        model = muat_model()
        res = deteksi_spam(pesan, model)
        tag = "[SPAM]" if res['label'] == 'Spam' else "[BUKAN SPAM]"
        print(f"\nPesan   : \"{pesan}\"")
        print(f"Hasil   : {tag} ({res['skor']:.2f}%)")
        print(f"Catatan : {res['keterangan']}\n")
        return

    model = muat_model()
    mode_uji_chat(model)

if __name__ == '__main__':
    main()
