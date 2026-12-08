import argparse
import json
import math
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"


class BigramLM:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.vocab = []
        self.vocab_set = set()
        self.V = 0

    def fit(self, words: list[str]):
        self.unigram_counts = Counter(words)
        self.vocab = sorted(self.unigram_counts.keys())
        self.vocab_set = set(self.vocab)
        self.V = len(self.vocab)

        self.bigram_counts = defaultdict(Counter)
        for v, w in zip(words[:-1], words[1:]):
            self.bigram_counts[v][w] += 1

    def prob(self, v: str, w: str, alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        c_v = self.unigram_counts.get(v, 0)
        c_vw = self.bigram_counts[v].get(w, 0) if v in self.bigram_counts else 0
        return (c_vw + a) / (c_v + a * self.V)

    def logprob(self, words: list[str], alpha: float | None = None) -> float:
        if len(words) < 2:
            return 0.0
        total_lp = 0.0
        for v, w in zip(words[:-1], words[1:]):
            p = self.prob(v, w, alpha=alpha)
            total_lp += math.log(p)
        return total_lp

    def perplexity(self, words: list[str], alpha: float | None = None) -> float:
        n = len(words) - 1
        if n <= 0:
            return float("inf")
        lp = self.logprob(words, alpha=alpha)
        return math.exp(-lp / n)

    def generate(
        self,
        start_word: str,
        length: int = 30,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> str:
        if rng is None:
            rng = np.random.default_rng(42)

        curr = start_word
        if curr not in self.vocab_set:
            curr = rng.choice(self.vocab)

        result = [curr]
        for _ in range(length - 1):
            next_counts = self.bigram_counts.get(curr)
            if not next_counts:
                curr = rng.choice(self.vocab)
                result.append(curr)
                continue

            words_list = list(next_counts.keys())
            counts_arr = np.array(list(next_counts.values()), dtype=np.float64)
            probs = counts_arr / counts_arr.sum()

            # Применение температуры в логарифмическом пространстве для численной устойчивости
            logits = np.log(probs) / temperature
            logits -= np.max(logits)
            exp_logits = np.exp(logits)
            probs_temp = exp_logits / exp_logits.sum()

            curr = str(rng.choice(words_list, p=probs_temp))
            result.append(curr)

        return " ".join(result)


class BPETokenizer:
    def __init__(self):
        self.merges: list[list[str]] = []
        self.merge_ranks: dict[tuple[str, str], int] = {}
        self.vocab: set[str] = set()

    def train(self, word_counts: Counter, num_merges: int = 1500, min_freq: int = 2):
        # Представляем каждое слово как кортеж символов с маркером конца слова
        splits: dict[tuple[str, ...], int] = {}
        for word, freq in word_counts.items():
            if freq >= min_freq:
                symbols = tuple(list(word) + ["</w>"])
                splits[symbols] = freq
                self.vocab.update(symbols)

        self.merges = []
        self.merge_ranks = {}

        for rank in range(num_merges):
            pair_freqs = Counter()
            for symbols, freq in splits.items():
                if len(symbols) < 2:
                    continue
                for i in range(len(symbols) - 1):
                    pair_freqs[(symbols[i], symbols[i + 1])] += freq

            if not pair_freqs:
                break

            best_pair = max(pair_freqs.items(), key=lambda x: x[1])[0]
            self.merges.append([best_pair[0], best_pair[1]])
            self.merge_ranks[best_pair] = rank
            self.vocab.add(best_pair[0] + best_pair[1])

            # Обновляем разбиения в словаре
            new_splits: dict[tuple[str, ...], int] = {}
            a, b = best_pair
            ab = a + b
            for symbols, freq in splits.items():
                if len(symbols) < 2:
                    new_splits[symbols] = freq
                    continue
                new_sym = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                        new_sym.append(ab)
                        i += 2
                    else:
                        new_sym.append(symbols[i])
                        i += 1
                new_splits[tuple(new_sym)] = freq
            splits = new_splits

    def tokenize_word(self, word: str) -> list[str]:
        symbols = list(word) + ["</w>"]
        while len(symbols) > 1:
            best_rank = float("inf")
            best_idx = -1
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair, float("inf"))
                if rank < best_rank:
                    best_rank = rank
                    best_idx = i

            if best_idx == -1:
                break

            merged = symbols[best_idx] + symbols[best_idx + 1]
            symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2 :]

        return symbols


def download_and_preprocess(corpus_path: Path) -> list[str]:
    if not corpus_path.exists():
        print(f"Скачивание корпуса из {CORPUS_URL}...")
        urllib.request.urlretrieve(CORPUS_URL, corpus_path)

    text = corpus_path.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")
    words = re.findall(r"[а-я]+(?:-[а-я]+)*", text)
    return words


def main():
    parser = argparse.ArgumentParser(description="Лабораторная работа 1: N-граммы и BPE")
    parser.add_argument("--fast", action="store_true", help="Быстрый режим для отладки и CI")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    artifacts_dir = base_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = base_dir / "corpus.txt"

    # 1. Загрузка и разбиение корпуса
    words = download_and_preprocess(corpus_path)
    total_words = len(words)
    split_idx = int(total_words * 0.9)
    train_words = words[:split_idx]
    val_words = words[split_idx:]

    # 2. Обучение биграммной модели
    lm = BigramLM(alpha=0.01)
    lm.fit(train_words)

    top20 = [[w, c] for w, c in lm.unigram_counts.most_common(20)]

    # 3. Оценка перплексии на отложенной выборке
    perplexities = {}
    for a in [1, 0.1, 0.01]:
        perplexities[str(a)] = round(lm.perplexity(val_words, alpha=float(a)), 4)

    # 4. Правдоподобие связного и перемешанного предложений
    sentence_words = val_words[:12]
    shuffled_words = sentence_words.copy()
    py_rng = random.Random(42)
    while shuffled_words == sentence_words:
        py_rng.shuffle(shuffled_words)

    unseen_pairs = sum(
        1
        for v, w in zip(sentence_words[:-1], sentence_words[1:])
        if lm.bigram_counts[v].get(w, 0) == 0
    )

    likelihood_data = {
        "sentence": " ".join(sentence_words),
        "shuffled": " ".join(shuffled_words),
        "alpha": 0.01,
        "logprob_sentence": round(lm.logprob(sentence_words, alpha=0.01), 4),
        "logprob_shuffled": round(lm.logprob(shuffled_words, alpha=0.01), 4),
        "unseen_pairs_in_sentence": unseen_pairs,
    }

    # 5. Генерация текстов с температурой
    np_rng = np.random.default_rng(42)
    generations = []
    for temp in [0.5, 1, 2]:
        for start in ["князь", "она"]:
            gen_text = lm.generate(start_word=start, length=30, temperature=float(temp), rng=np_rng)
            generations.append({
                "temperature": temp,
                "start": start,
                "text": gen_text,
            })

    bigram_artifact = {
        "corpus": "WarAndPeace.txt",
        "words": total_words,
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": lm.V,
        "top20": top20,
        "perplexity": perplexities,
        "likelihood": likelihood_data,
        "generation": generations,
    }

    with open(artifacts_dir / "bigram.json", "w", encoding="utf-8") as f:
        json.dump(bigram_artifact, f, ensure_ascii=False, indent=2)

    # 6. Обучение и применение BPE
    num_merges = 250 if args.fast else 1600
    min_freq = 5 if args.fast else 2

    all_word_counts = Counter(words)
    bpe = BPETokenizer()
    bpe.train(all_word_counts, num_merges=num_merges, min_freq=min_freq)

    # Применяем ко всему корпусу (через кэш уникальных слов для высокой скорости)
    word_to_tokens = {w: bpe.tokenize_word(w) for w in all_word_counts}

    total_chars = sum(len(w) * freq for w, freq in all_word_counts.items())
    total_tokens_bpe = sum(len(word_to_tokens[w]) * freq for w, freq in all_word_counts.items())
    tokens_per_word = round(total_tokens_bpe / total_words, 4)
    compression_vs_chars = round(total_chars / total_tokens_bpe, 4)

    example_words = ["наполеон", "сказала", "неудовольствие", "война", "князь"]
    examples_dict = {w: bpe.tokenize_word(w) for w in example_words}

    bpe_artifact = {
        "num_merges": len(bpe.merges),
        "vocab_size": len(bpe.vocab),
        "merges": bpe.merges,
        "stats": {
            "chars": total_chars,
            "words": total_words,
            "tokens_bpe": total_tokens_bpe,
            "tokens_per_word": tokens_per_word,
            "compression_vs_chars": compression_vs_chars,
        },
        "examples": examples_dict,
    }

    with open(artifacts_dir / "bpe.json", "w", encoding="utf-8") as f:
        json.dump(bpe_artifact, f, ensure_ascii=False, indent=2)
    print("Готово! Артефакты сохранены в", artifacts_dir)
    
    
if __name__ == "__main__":
    main()

