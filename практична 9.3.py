import string
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer, WordNetLemmatizer


# Завантаження необхідних ресурсів NLTK (виконається один раз, якщо їх ще немає)
def ensure_nltk_data():
  resources = [
      ("corpora/gutenberg", "gutenberg"),
      ("corpora/stopwords", "stopwords"),
      ("corpora/wordnet", "wordnet"),
      ("corpora/omw-1.4", "omw-1.4"),
      ("tokenizers/punkt", "punkt"),
      ("tokenizers/punkt_tab", "punkt_tab"),
  ]
  for path, pkg in resources:
    try:
      nltk.data.find(path)
    except LookupError:
      nltk.download(pkg, quiet=True)


ensure_nltk_data()

# Виведення списку доступних текстів Project Gutenberg та завантаження варіанту 11
print("Доступні тексти Gutenberg:", gutenberg.fileids())
file_id = "chesterton-thursday.txt"

# Отримуємо токени/слова тексту (за аналогією з прикладом gutenberg.words(...))
words = list(gutenberg.words(file_id))

# 1. Кількість слів і кількість унікальних слів та їх порівняння
total_words = len(words)
# Приводимо до нижнього регістру, щоб уникнути дублювання типу "The" і "the"
unique_words = len(set(w.lower() for w in words))
ratio = (unique_words / total_words * 100) if total_words else 0

print("\n=== 1. Загальна та унікальна лексика ===")
print(f"Кількість слів у тексті ({file_id}): {total_words}")
print(f"Кількість унікальних слів (без урахування регістру): {unique_words}")
print(
    f"Різниця (повторень / службових та інших елементів): {total_words - unique_words}"
)
print(
    f"Частка унікальних слів від загальної кількості: {ratio:.2f}% "
    f"({'унікальних значно менше, що типово для великих текстів через часті службові слова та повтори'})"
)


def plot_top_words(word_freq_pairs, title, ylabel="Частота"):
  labels = [w for w, _ in word_freq_pairs]
  counts = [c for _, c in word_freq_pairs]

  plt.figure(figsize=(10, 5))
  bars = plt.bar(labels, counts, color="steelblue", edgecolor="black")
  plt.title(title)
  plt.xlabel("Слова")
  plt.ylabel(ylabel)
  plt.xticks(rotation=30, ha="right")
  plt.grid(axis="y", linestyle="--", alpha=0.6)

  for bar, count in zip(bars, counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(count),
        ha="center",
        va="bottom",
        fontsize=9,
    )

  plt.tight_layout()
  plt.show()


# 2. 10 найбільш вживаних слів у вихідному тексті + стовпчаста діаграма
fdist_raw = FreqDist(w.lower() for w in words)
top_10_raw = fdist_raw.most_common(10)

print("\n=== 2. 10 найбільш вживаних слів (вихідний текст) ===")
for word, count in top_10_raw:
  print(f"{word}: {count}")

plot_top_words(
    top_10_raw, f"Топ-10 слів у тексті {file_id} (до очищення)"
)

# 3. Видалення стоп-слів і пунктуації + нові топ-10 слів + стовпчаста діаграма
stop_words = set(stopwords.words("english"))
punct_table = str.maketrans("", "", string.punctuation)

cleaned_words = []
for w in words:
  w_clean = w.translate(punct_table).lower().strip()
  if w_clean.isalpha() and w_clean not in stop_words:
    cleaned_words.append(w_clean)

fdist_clean = FreqDist(cleaned_words)
top_10_clean = fdist_clean.most_common(10)

print(
    "\n10 найбільш вживаних слів (після видалення стоп-слів і"
    " пунктуації)"
)
for word, count in top_10_clean:
  print(f"{word}: {count}")

plot_top_words(
    top_10_clean,
    f"Топ-10 слів у тексті {file_id} (без стоп-слів та пунктуації)",
)

# 4. Лематизація (WordNetLemmatizer) та стемінг (PorterStemmer) + топ-10 слів
lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(w) for w in cleaned_words]
fdist_lemma = FreqDist(lemmatized_words)
top_10_lemma = fdist_lemma.most_common(10)

print("\n10 найбільш вживаних слів після лематизації")
for word, count in top_10_lemma:
  print(f"{word}: {count}")

stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(w) for w in cleaned_words]
fdist_stem = FreqDist(stemmed_words)
top_10_stem = fdist_stem.most_common(10)

print("\n10 найбільш вживаних слів після стемінгу")
for word, count in top_10_stem:
  print(f"{word}: {count}")