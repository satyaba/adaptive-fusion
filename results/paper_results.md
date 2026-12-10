# Ringkasan hasil (paper)

Dibuat otomatis oleh `scripts/paper_results.py` dari `gmm_router_summary.json` tiap dataset (aturan 6 `AGENTS.md`).

## Cara membaca

Baris **Global ...** = baseline (satu operator untuk semua sampel); baris **Dynamic** = metode usulan (router per sampel). Pertanyaan utama: apakah Dynamic mengalahkan **Global terbaik (by val)** dan mendekati **Oracle**, dan apakah ia berbeda dari **router mayoritas** (kalau sama, router tidak belajar apa-apa). Semua angka dihitung pada test set, dilaporkan sebagai mean ± std antar 3 seed.

## Istilah

| Istilah | Arti |
|---|---|
| Accuracy | proporsi prediksi benar pada test set. |
| F1 (kelas positif) | harmonic mean precision dan recall kelas positif. |
| ROC-AUC | kualitas ranking probabilitas; 0.5 = acak, 1.0 = sempurna. |
| Global Fusion | satu operator fusion untuk semua sampel (baseline). |
| mean / concat / cross_attn | tiga operator penggabungan modalitas. |
| cross_attn | query = satu modalitas, key/value = sisanya. |
| Global terbaik (by val) | operator global paling akurat di val (dipilih di val). |
| Dynamic Fusion (GMM+MLP) | metode usulan: router memilih operator per sampel. |
| GMM | Gaussian Mixture Model; posterior cluster jadi sinyal routing. |
| MLP router | jaringan kecil: sinyal routing -> pilihan operator. |
| Label router (OOF) | target router: operator dengan P(kelas benar) tertinggi. |
| OOF (out-of-fold) | prediksi model yang tak melihat sampel itu saat latih. |
| Router mayoritas | baseline: selalu pilih operator terbanyak. |
| Router acak | baseline: pilih operator acak per sampel. |
| Oracle | batas atas: pilih operator yang benar bila ada (pakai label test). |
| Oracle gap | oracle - akurasi baris = ruang perbaikan teoretis. |
| Dynamic - Global terbaik | selisih akurasi; positif = Dynamic menang. |
| McNemar | uji pasangan pada sampel yang tidak sepakat; p kecil = beda. |
| b / c (McNemar) | b = benar di Dynamic salah di Global; c = sebaliknya. |
| seed | nomor inisialisasi acak; 3 seed -> mean ± std. |
| mean ± std | rata-rata dan simpangan baku antar seed (stabilitas). |
| Kontrol permutasi | uji null: acak label router lalu ulangi seleksi. |
| val / test | val untuk memilih; test dievaluasi sekali di akhir. |

## Accuracy (test, mean ± std antar 3 seed)

| Baris | Clothing 85k | Electronics 85k | MOSEI |
|---|---|---|---|
| Global mean | 0.9515 ± 0.0014 | 0.9524 ± 0.0002 | 0.8022 ± 0.0035 |
| Global concat | 0.9520 ± 0.0013 | 0.9518 ± 0.0015 | 0.7984 ± 0.0016 |
| Global cross_attn | 0.9518 ± 0.0006 | 0.9532 ± 0.0003 | 0.7723 ± 0.0084 |
| Global terbaik (by val) | 0.9517 ± 0.0006 | 0.9528 ± 0.0009 | 0.7977 ± 0.0004 |
| **Dynamic (GMM+MLP)** | 0.9516 ± 0.0009 | 0.9529 ± 0.0010 | 0.7971 ± 0.0052 |
| Router mayoritas | 0.9518 ± 0.0006 | 0.9529 ± 0.0007 | 0.8022 ± 0.0035 |
| Router acak | 0.9519 ± 0.0012 | 0.9524 ± 0.0009 | 0.7902 ± 0.0024 |
| Oracle (batas atas) | 0.9624 ± 0.0017 | 0.9608 ± 0.0017 | 0.8634 ± 0.0016 |

## F1 (positif) (test, mean ± std antar 3 seed)

| Baris | Clothing 85k | Electronics 85k | MOSEI |
|---|---|---|---|
| Global mean | 0.9674 ± 0.0008 | 0.9684 ± 0.0002 | 0.8695 ± 0.0007 |
| Global concat | 0.9677 ± 0.0007 | 0.9679 ± 0.0011 | 0.8669 ± 0.0011 |
| Global cross_attn | 0.9675 ± 0.0006 | 0.9688 ± 0.0003 | 0.8498 ± 0.0038 |
| Global terbaik (by val) | 0.9675 ± 0.0006 | 0.9686 ± 0.0006 | 0.8673 ± 0.0016 |
| **Dynamic (GMM+MLP)** | 0.9673 ± 0.0008 | 0.9687 ± 0.0007 | 0.8664 ± 0.0023 |
| Router mayoritas | 0.9675 ± 0.0006 | 0.9688 ± 0.0005 | 0.8695 ± 0.0007 |
| Router acak | 0.9676 ± 0.0008 | 0.9683 ± 0.0007 | 0.8616 ± 0.0003 |

## ROC-AUC (test, mean ± std antar 3 seed)

| Baris | Clothing 85k | Electronics 85k | MOSEI |
|---|---|---|---|
| Global mean | 0.9874 ± 0.0003 | 0.9854 ± 0.0003 | 0.8513 ± 0.0031 |
| Global concat | 0.9874 ± 0.0003 | 0.9856 ± 0.0002 | 0.8519 ± 0.0026 |
| Global cross_attn | 0.9875 ± 0.0002 | 0.9853 ± 0.0004 | 0.7996 ± 0.0068 |
| Global terbaik (by val) | 0.9876 ± 0.0002 | 0.9855 ± 0.0004 | 0.8516 ± 0.0031 |
| **Dynamic (GMM+MLP)** | 0.9872 ± 0.0002 | 0.9854 ± 0.0004 | 0.8414 ± 0.0165 |
| Router mayoritas | 0.9875 ± 0.0002 | 0.9854 ± 0.0004 | 0.8513 ± 0.0031 |
| Router acak | 0.9873 ± 0.0002 | 0.9851 ± 0.0008 | 0.8337 ± 0.0031 |

## Dynamic − Global terbaik (accuracy)

| Dataset | mean ± std | per seed |
|---|---|---|
| Clothing 85k | -0.0002 ± 0.0004 | +0.0002, -0.0005, -0.0003 |
| Electronics 85k | +0.0002 ± 0.0003 | +0.0000, +0.0000, +0.0005 |
| MOSEI | -0.0006 ± 0.0051 | +0.0006, -0.0062, +0.0036 |

## Oracle gap (oracle − dynamic / oracle − global terbaik)

| Dataset | oracle − dynamic | oracle − global terbaik (val) |
|---|---|---|
| Clothing 85k | +0.0108 | +0.0106 |
| Electronics 85k | +0.0079 | +0.0081 |
| MOSEI | +0.0663 | +0.0656 |

## McNemar (Dynamic vs Global terbaik, per seed)

| Dataset | per seed (b / c / p) |
|---|---|
| Clothing 85k | 42: 71/67/0.799 (cross_attn); 43: 21/29/0.322 (cross_attn); 44: 25/30/0.590 (mean) |
| Electronics 85k | 42: 4/4/1.000 (concat); 43: 0/0/1.000 (cross_attn); 44: 23/14/0.188 (concat) |
| MOSEI | 42: 98/95/0.886 (mean); 43: 70/99/0.031 (concat); 44: 103/86/0.244 (concat) |

b = benar di Dynamic tetapi salah di Global terbaik; c = kebalikannya. p dari uji binomial exact dua sisi.
