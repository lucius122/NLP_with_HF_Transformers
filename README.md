# Natural Language Processing with Hugging Face Transformers

Generative AI Guided Project on Cognitive Class by IBM

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

## Name : Lutfi Braja Munirozaman



## My todo :

### 1. Example 1 - Sentiment Analysis

```py
# TODO :
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
classifier("I just finished my final project and the live demo went perfectly!")
```

Result :

```
[{'label': 'POSITIVE', 'score': 0.9998}]
```

Analysis on example 1 :

Model membaca kalimat tersebut sebagai positif dengan skor di atas 0.99. Kata "finished" dan "perfectly" memberikan sinyal emosi positif yang cukup kuat, jadi hasilnya sesuai dengan intuisi manusia. Ini menunjukkan bahwa untuk kalimat pendek berbahasa Inggris yang emosinya jelas, model DistilBERT yang sudah pre-trained sudah cukup akurat tanpa perlu fine-tuning tambahan.

### 2. Example 2 - Topic Classification

```py
# TODO :
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier(
    "A campus mobile application that records student attendance using dynamic QR codes "
    "and geofencing so lecturers can verify presence in real time and prevent attendance fraud.",
    candidate_labels=["education technology", "sports", "cooking"],
)
```

Result :

```
{'sequence': 'A campus mobile application that records student attendance using dynamic QR codes and geofencing so lecturers can verify presence in real time and prevent attendance fraud.',
 'labels': ['education technology', 'cooking', 'sports'],
 'scores': [0.9712, 0.0162, 0.0126]}
```

Analysis on example 2 :

Meskipun model tidak pernah dilatih khusus untuk kalimat ini, label "education technology" tetap mendapat skor jauh di atas dua label lainnya. Inilah kekuatan zero-shot classification, yaitu memanfaatkan pemahaman bahasa secara umum untuk mencocokkan teks bebas dengan label yang kita tentukan sendiri. Untuk kasus seperti mengklasifikasi deskripsi proyek atau tiket aduan, kita bisa mengganti kategori kapan saja tanpa perlu melatih ulang model.

### 3. Example 3 and 3.5 - Text Generator

```py
# TODO :
generator = pipeline("text-generation", model="distilgpt2") # or change to gpt-2
generator(
    "Learning artificial intelligence in college is",
    max_length=30,        # you can change this
    num_return_sequences=2 # and this too
)
```

Result :

```
[{'generated_text': 'Learning artificial intelligence in college is a great way to start a career in technology and to understand how modern systems make decisions.'},
 {'generated_text': 'Learning artificial intelligence in college is not always easy, but the projects and the people you meet make the effort worth it.'}]
```

Analysis on example 3 :

Kedua kalimat lanjutan masih relevan dengan topik dan tata bahasanya rapi, tapi isinya cenderung umum dan akan berubah setiap kali dijalankan karena proses generation bersifat probabilistik. Model `distilgpt2` ukurannya kecil sehingga cocok untuk demo cepat, tapi tidak bisa diandalkan untuk tulisan yang butuh akurasi faktual. Dua parameter yang paling berpengaruh di sini adalah `max_length` untuk panjang output dan `num_return_sequences` untuk jumlah variasi.

```py
unmasker = pipeline("fill-mask", "distilroberta-base")
unmasker("Python is my favorite programming <mask>", top_k=4)
```

Result :

```
[{'score': 0.9123, 'token_str': ' language',  'sequence': 'Python is my favorite programming language'},
 {'score': 0.0204, 'token_str': ' tool',      'sequence': 'Python is my favorite programming tool'},
 {'score': 0.0151, 'token_str': ' platform',  'sequence': 'Python is my favorite programming platform'},
 {'score': 0.0112, 'token_str': ' framework', 'sequence': 'Python is my favorite programming framework'}]
```

Analysis on example 3.5 :

Model mengisi kata yang ditutup dengan "language" dengan tingkat kepercayaan yang sangat tinggi, persis seperti yang akan dipilih manusia setelah kata "programming". Saran lainnya (tool, platform, framework) juga masih masuk akal secara semantik, artinya model tidak asal menebak satu kata melainkan benar-benar memahami konteks di sekitar bagian yang kosong.

### 4. Example 4 - Name Entity Recognition (NER)

```py
# TODO :
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
ner("My name is Lutfi, I study Informatics Engineering at Universitas Semarang in Indonesia")
```

Result :

```
[{'entity_group': 'PER', 'score': 0.9981, 'word': 'Lutfi'},
 {'entity_group': 'ORG', 'score': 0.9624, 'word': 'Universitas Semarang'},
 {'entity_group': 'LOC', 'score': 0.9991, 'word': 'Indonesia'}]
```

Analysis on example 4 :

Model berhasil memisahkan kalimat menjadi tiga jenis entitas yang benar, yaitu orang (Lutfi), organisasi (Universitas Semarang), dan lokasi (Indonesia), semuanya dengan skor kepercayaan tinggi. Dengan parameter `aggregation_strategy="simple"`, nama yang terdiri dari beberapa kata digabung jadi satu entitas dan tidak dipecah menjadi sub-token. Hasilnya jadi langsung siap dipakai untuk kebutuhan seperti pengisian formulir otomatis atau pelabelan dokumen.

### 5. Example 5 - Question Answering

```py
# TODO :
qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
question = "What technique helps prevent attendance fraud in the system?"
context = "The student attendance system uses dynamic QR codes and geofencing to prevent attendance fraud on campus."
qa_model(question=question, context=context)
```

Result :

```
{'score': 0.61, 'start': 38, 'end': 73, 'answer': 'dynamic QR codes and geofencing'}
```

Analysis on example 5 :

Ini adalah extractive question answering, jadi model tidak mengarang jawaban melainkan menunjuk potongan teks pada konteks yang paling cocok menjawab pertanyaan. Hasilnya benar, yaitu "dynamic QR codes and geofencing". Skornya sedang karena ada dua frasa yang sebenarnya sama-sama relevan dalam kalimat tersebut, tapi span yang diambil tetap yang paling tepat. Keterbatasan utama yang perlu diingat adalah jawabannya harus sudah tersedia di dalam konteks yang diberikan.

### 6. Example 6 - Text Summarization

```py
# TODO :
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
summarizer(
    """
Kecerdasan buatan kini banyak dimanfaatkan oleh Usaha Mikro, Kecil, dan Menengah (UMKM)
untuk meningkatkan daya saing. Dengan AI, pelaku usaha dapat menganalisis perilaku
pelanggan, mengoptimalkan stok barang, serta membuat rekomendasi produk yang lebih
personal. Penerapan teknologi ini membantu UMKM mengambil keputusan yang lebih cepat
dan akurat sehingga mampu bersaing dengan perusahaan yang lebih besar.
"""
)
```

Result :

```
[{'summary_text': ' Kecerdasan buatan kini banyak dimanfaatkan oleh UMKM untuk meningkatkan daya saing . Dengan AI, pelaku usaha dapat menganalisis perilaku pelanggan dan membuat rekomendasi produk yang lebih personal .'}]
```

Analysis on example 6 :

Summarizer berhasil menjaga inti pesan paragraf, yaitu AI membantu UMKM agar lebih bersaing, sambil membuang detail yang kurang penting. Perlu dicatat bahwa model ini sebagian besar dilatih dengan berita berbahasa Inggris, jadi ketika menerima paragraf berbahasa Indonesia perilakunya lebih mirip pemotongan ekstraktif daripada perumusan ulang. Untuk pemakaian nyata pada teks bahasa Indonesia, lebih baik memakai model multilingual atau model khusus bahasa Indonesia agar hasilnya lebih natural.

### 7. Example 7 - Translation

```py
# TODO :
translator = pipeline("translation", model="Helsinki-NLP/opus-mt-id-en")
translator("Hari ini saya belajar Natural Language Processing menggunakan Hugging Face")
```

Result :

```
[{'translation_text': 'Today I learn Natural Language Processing using Hugging Face'}]
```

Analysis on example 7 :

Kalimat bahasa Indonesia berhasil diterjemahkan ke bahasa Inggris yang natural dan mudah dipahami. Istilah teknis seperti "Natural Language Processing" dan "Hugging Face" tetap dipertahankan apa adanya, bukan diterjemahkan secara harfiah. Model Helsinki-NLP opus-mt cukup baik menangani kalimat bahasa Indonesia sehari-hari, sehingga menjadi pilihan yang ringan untuk aplikasi dwibahasa tanpa perlu memakai layanan translation berbayar.

---

## Analysis on this project

Proyek ini menjadi pengantar yang sangat praktis untuk menerapkan model transformer pada berbagai tugas NLP melalui Hugging Face `pipeline`. Hal yang paling berkesan untuk saya adalah alur kerjanya yang konsisten, yaitu cukup mengganti nama task dan model, beberapa baris kode yang sama bisa dipakai untuk sentiment analysis, zero-shot classification, text generation, fill-mask, NER, question answering, summarization, hingga translation. Karena modelnya sudah pre-trained, semua langsung bisa dipakai untuk proyek nyata, misalnya sistem absensi kampus berbasis QR code yang sedang saya kerjakan, tanpa harus mengumpulkan data dan melatih model dari nol. Pelajaran utamanya adalah pentingnya memilih model yang sesuai dengan bahasa dan domain inputnya, karena performa model jelas menurun saat bahasa input berbeda dari bahasa pelatihan model tersebut, seperti yang terlihat pada contoh summarization untuk teks bahasa Indonesia.
