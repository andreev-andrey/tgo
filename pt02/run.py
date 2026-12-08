import argparse
import csv
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CORPUS_URL = "https://githubusercontent.com"


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_and_preprocess(corpus_path: Path) -> list[str]:
    if not corpus_path.exists():
        print(f"Скачивание корпуса из {CORPUS_URL}...")
        urllib.request.urlretrieve(CORPUS_URL, corpus_path)
    text = corpus_path.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


class BPETokenizer:
    def __init__(self, bpe_json_path: Path, all_words: list[str]):
        data = json.loads(bpe_json_path.read_text(encoding="utf-8"))
        self.merges: list[tuple[str, str]] = [(pair[0], pair[1]) for pair in data["merges"]]
        self.merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self.num_merges = len(self.merges)

        base_chars = set()
        for w in set(all_words):
            base_chars.update(w)
        base_tokens = sorted(base_chars) + ["</w>"]
        merged_tokens = [a + b for a, b in self.merges]

        vocab_list = []
        seen = set()
        for tok in base_tokens + merged_tokens:
            if tok not in seen:
                seen.add(tok)
                vocab_list.append(tok)

        self.id_to_token = vocab_list
        self.token_to_id = {tok: idx for idx, tok in enumerate(vocab_list)}
        self.vocab_size = len(vocab_list)
        self._word_cache: dict[str, list[int]] = {}

    def encode_word(self, word: str) -> list[int]:
        if word in self._word_cache:
            return self._word_cache[word]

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
            symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2:]

        ids = [self.token_to_id[s] for s in symbols if s in self.token_to_id]
        self._word_cache[word] = ids
        return ids

    def encode_words(self, words: list[str]) -> list[int]:
        ids = []
        for w in words:
            ids.extend(self.encode_word(w))
        return ids

    def encode_text(self, text: str) -> list[int]:
        text = text.lower().replace("ё", "е")
        words = re.findall(r"[а-я]+(?:-[а-я]+)*", text)
        return self.encode_words(words)

    def decode(self, ids: list[int]) -> str:
        tokens = [self.id_to_token[i] for i in ids if 0 <= i < self.vocab_size]
        raw = "".join(tokens)
        words = raw.replace("</w>", " ").strip()
        return re.sub(r"\s+", " ", words)


class BigramLM:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.V = 0

    def fit(self, words: list[str]):
        self.unigram_counts = Counter(words)
        self.V = len(self.unigram_counts)
        self.bigram_counts = defaultdict(Counter)
        for v, w in zip(words[:-1], words[1:]):
            self.bigram_counts[v][w] += 1

    def prob(self, v: str, w: str) -> float:
        c_v = self.unigram_counts.get(v, 0)
        c_vw = self.bigram_counts[v].get(w, 0) if v in self.bigram_counts else 0
        return (c_vw + self.alpha) / (c_v + self.alpha * self.V)

    def nats_total(self, words: list[str]) -> float:
        total = 0.0
        for v, w in zip(words[:-1], words[1:]):
            total -= math.log(self.prob(v, w))
        return total


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, context: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        mask = torch.tril(torch.ones(context, context, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, context, context))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, context: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 512,
        context: int = 128,
    ):
        super().__init__()
        self.context = context
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, context) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


def get_batch(data_tensor: torch.Tensor, batch_size: int, context: int, device: torch.device):
    max_start = len(data_tensor) - context - 1
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data_tensor[i : i + context] for i in starts]).to(device)
    y = torch.stack([data_tensor[i + 1 : i + context + 1] for i in starts]).to(device)
    return x, y


@torch.no_grad()
def evaluate_val_loss(model: nn.Module, val_batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    total_loss = 0.0
    for x, y in val_batches:
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
    model.train()
    return total_loss / len(val_batches)


@torch.no_grad()
def generate_tokens(
    model: TinyTransformerLM,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    device: torch.device = torch.device("cpu"),
) -> tuple[str, list[int]]:
    model.eval()
    prompt_ids = tokenizer.encode_text(prompt)
    ctx_ids = list(prompt_ids)
    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        cond = torch.tensor([ctx_ids[-model.context:]], dtype=torch.long, device=device)
        logits = model(cond)[:, -1, :].squeeze(0)

        if temperature == 0.0:
            next_id = int(torch.argmax(logits).item())
        else:
            scaled_logits = logits / temperature
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                sorted_indices_to_remove[0] = False

                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                scaled_logits[indices_to_remove] = float("-inf")

            probs = F.softmax(scaled_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        ctx_ids.append(next_id)
        generated_ids.append(next_id)

    full_text = tokenizer.decode(prompt_ids + generated_ids)
    model.train()
    return full_text, generated_ids


def find_loop_start(ids: list[int], n: int = 4) -> int | None:
    seen: set[tuple[int, ...]] = set()
    for i in range(len(ids) - n + 1):
        gram = tuple(ids[i : i + n])
        if gram in seen:
            return i
        seen.add(gram)
    return None

@torch.no_grad()
def compute_transformer_nats(
    model: TinyTransformerLM, token_ids: list[int], device: torch.device
) -> tuple[float, int]:
    model.eval()
    total_nats = 0.0
    evaluated_tokens = 0
    ctx = model.context

    full_t = torch.tensor(token_ids, dtype=torch.long, device=device)
    n_total = len(full_t)

    first_end = min(n_total, ctx + 1)
    if first_end > 1:
        inp = full_t[: first_end - 1].unsqueeze(0)
        tgt = full_t[1:first_end]
        logits = model(inp).squeeze(0)
        total_nats += F.cross_entropy(logits, tgt, reduction="sum").item()
        evaluated_tokens += len(tgt)

    if n_total > ctx + 1:
        windows = []
        targets = []
        for pos in range(ctx + 1, n_total):
            windows.append(full_t[pos - ctx : pos])
            targets.append(full_t[pos])

        batch_size = 256
        for start in range(0, len(windows), batch_size):
            batch_x = torch.stack(windows[start : start + batch_size])
            batch_y = torch.stack(targets[start : start + batch_size])
            logits = model(batch_x)[:, -1, :]
            total_nats += F.cross_entropy(logits, batch_y, reduction="sum").item()
            evaluated_tokens += len(batch_y)

    model.train()
    return total_nats, evaluated_tokens


def main():
    parser = argparse.ArgumentParser(description="Практическая работа 2: Свой трансформер")
    parser.add_argument("--fast", action="store_true", help="Быстрый прогон для отладки и CI")
    parser.add_argument(
        "--bpe",
        type=str,
        default=None,
        help="Путь до файла bpe.json из первой работы",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    artifacts_dir = base_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    bpe_path = Path(args.bpe) if args.bpe else (base_dir.parent / "pt01" / "artifacts" / "bpe.json")
    if not bpe_path.exists():
        raise FileNotFoundError(f"Не найден файл BPE-токенизатора: {bpe_path}")

    pt01_corpus = base_dir.parent / "pt01" / "corpus.txt"
    corpus_path = pt01_corpus if pt01_corpus.exists() else (base_dir / "corpus.txt")

    seed = 42
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    words = download_and_preprocess(corpus_path)
    split_idx = int(len(words) * 0.9)
    train_words = words[:split_idx]
    val_words = words[split_idx:]

    tokenizer = BPETokenizer(bpe_path, words)
    train_ids = tokenizer.encode_words(train_words)
    val_ids = tokenizer.encode_words(val_words)

    train_tensor = torch.tensor(train_ids, dtype=torch.long)
    val_tensor = torch.tensor(val_ids, dtype=torch.long)

    d_model = 128
    n_layers = 4
    n_heads = 4
    d_ff = 512
    context = 128
    lr = 1e-3

    steps = 200 if args.fast else 2000
    batch_size = 16 if args.fast else 32
    eval_every = 25 if args.fast else 100
    sample_steps = {0, 50, 100, steps} if args.fast else {0, 100, 500, steps}

    model = TinyTransformerLM(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        context=context,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    val_rng = torch.Generator().manual_seed(seed)
    val_starts = torch.randint(0, len(val_tensor) - context - 1, (20,), generator=val_rng)
    fixed_val_x = torch.stack([val_tensor[i : i + context] for i in val_starts]).to(device)
    fixed_val_y = torch.stack([val_tensor[i + 1 : i + context + 1] for i in val_starts]).to(device)
    fixed_val_batches = [(fixed_val_x, fixed_val_y)]

    prompt = "князь андрей"
    curve_rows = []
    samples_list = []

    init_train_x, init_train_y = get_batch(train_tensor, batch_size, context, device)
    with torch.no_grad():
        init_logits = model(init_train_x)
        init_train_loss = F.cross_entropy(
            init_logits.view(-1, tokenizer.vocab_size), init_train_y.view(-1)
        ).item()
    init_val_loss = evaluate_val_loss(model, fixed_val_batches)
    curve_rows.append({
        "step": 0,
        "train_loss": round(init_train_loss, 4),
        "val_loss": round(init_val_loss, 4),
    })

    if 0 in sample_steps:
        set_seed(seed)
        text_0, _ = generate_tokens(
            model, tokenizer, prompt, max_new_tokens=60, temperature=0.8, device=device
        )
        samples_list.append({"step": 0, "text": text_0})

    start_time = time.time()
    running_loss = 0.0
    model.train()

    for step in range(1, steps + 1):
        xb, yb = get_batch(train_tensor, batch_size, context, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, tokenizer.vocab_size), yb.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if step % eval_every == 0:
            avg_train_loss = running_loss / eval_every
            running_loss = 0.0
            val_loss = evaluate_val_loss(model, fixed_val_batches)
            curve_rows.append({
                "step": step,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
            })

        if step in sample_steps:
            set_seed(seed + step)
            sample_text, _ = generate_tokens(
                model, tokenizer, prompt, max_new_tokens=60, temperature=0.8, device=device
            )
            samples_list.append({"step": step, "text": sample_text})

    train_minutes = round((time.time() - start_time) / 60.0, 3)

    tiny_config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "context": context,
        "n_params": n_params,
        "steps": steps,
        "batch": batch_size,
        "lr": lr,
        "seed": seed,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "bpe_merges": tokenizer.num_merges,
        "train_minutes": train_minutes,
        "device": str(device),
    }
    (artifacts_dir / "tiny_config.json").write_text(
        json.dumps(tiny_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with open(artifacts_dir / "train_curve.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(curve_rows)

    samples_artifact = {
        "prompt": prompt,
        "temperature": 0.8,
        "samples": samples_list,
    }
    (artifacts_dir / "samples.json").write_text(
        json.dumps(samples_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    gen_tokens_count = 40 if args.fast else 80
    gen_modes = [
        {"name": "greedy", "temperature": 0.0, "top_p": None},
        {"name": "t0.7", "temperature": 0.7, "top_p": None},
        {"name": "t1.5", "temperature": 1.5, "top_p": None},
        {"name": "top_p0.9", "temperature": 1.0, "top_p": 0.9},
    ]

    runs_output = []
    for idx, mode in enumerate(gen_modes):
        set_seed(seed + 100 + idx)
        gen_text, gen_ids = generate_tokens(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=gen_tokens_count,
            temperature=mode["temperature"],
            top_p=mode["top_p"],
            device=device,
        )
        run_entry = {
            "name": mode["name"],
            "temperature": mode["temperature"],
            "top_p": mode["top_p"],
            "text": gen_text,
            "ids": gen_ids,
            "n_tokens": len(gen_ids),
        }
        if mode["name"] == "greedy":
            run_entry["loop_start"] = find_loop_start(gen_ids, n=4)
        runs_output.append(run_entry)

    generation_artifact = {
        "model": "tiny",
        "prompt": prompt,
        "max_new_tokens": gen_tokens_count,
        "runs": runs_output,
    }
    (artifacts_dir / "generation.json").write_text(
        json.dumps(generation_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    eval_word_count = 300 if args.fast else 2000
    eval_words = val_words[:eval_word_count]

    bigram_alpha = 0.01
    bigram = BigramLM(alpha=bigram_alpha)
    bigram.fit(train_words)
    bg_nats_total = bigram.nats_total(eval_words)
    bg_tokens = len(eval_words) - 1
    bg_nats_per_word = bg_nats_total / eval_word_count
    bg_ppl_per_word = math.exp(bg_nats_per_word)

    eval_bpe_ids = tokenizer.encode_words(eval_words)
    tr_nats_total, tr_tokens = compute_transformer_nats(model, eval_bpe_ids, device)
    tr_nats_per_word = tr_nats_total / eval_word_count
    tr_ppl_per_word = math.exp(tr_nats_per_word)

    eval_artifact = {
        "words": eval_word_count,
        "bigram": {
            "alpha": bigram_alpha,
            "tokens": bg_tokens,
            "nats_total": round(bg_nats_total, 4),
            "nats_per_word": round(bg_nats_per_word, 4),
            "ppl_per_word": round(bg_ppl_per_word, 4),
        },
        "tiny": {
            "tokens": tr_tokens,
            "nats_total": round(tr_nats_total, 4),
            "nats_per_word": round(tr_nats_per_word, 4),
            "ppl_per_word": round(tr_ppl_per_word, 4),
        },
    }
    (artifacts_dir / "eval.json").write_text(
        json.dumps(eval_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Готово! Артефакты сохранены в", artifacts_dir)


if __name__ == "__main__":
    main()
