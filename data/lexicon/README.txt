KAMUS SENTIMEN InSet
=====================

Letakkan dua berkas berikut di folder ini:
  - positive.tsv
  - negative.tsv

Unduh dari repositori resmi InSet (Indonesia Sentiment Lexicon):
  https://github.com/fajri91/InSet

Format tiap baris (dipisah TAB):
  kata<TAB>bobot

Contoh:
  bagus	4
  buruk	-3

Program akan menjumlahkan bobot kata pada tiap berita untuk menentukan
label awal: skor > 0 -> positif, skor < 0 -> negatif, skor = 0 -> netral.
Label awal ini dapat disunting manual pada menu Pelabelan.
