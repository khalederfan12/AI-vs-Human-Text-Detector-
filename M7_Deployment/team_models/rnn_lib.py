"""
rnn_lib.py  --  M2 (RNN Model Engineer)
Everything needed to build / train / load / run the from-scratch RNN classifier.
Shared with M6 (evaluation) and M7 (inference app) so they can load the checkpoints.

NO nn.RNN / nn.LSTM / nn.GRU is used: the recurrent cell is written by hand
    h_t = tanh( x_t W_xh + h_{t-1} W_hh + b_h )
"""
import os, re, json, math, time, random, shutil
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, UNK = "<PAD>", "<UNK>"
PAD_ID, UNK_ID = 0, 1
THRESHOLD = 0.5  # decision threshold on the sigmoid probability (AI = positive class)


# ----------------------------------------------------------------------------- reproducibility
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- tokenisation / vocab
# "preprocessed" text is already lowercase / no punctuation / lemmatised by M1 -> whitespace split.
# "raw" text keeps case, punctuation and digits (they are style cues): words and each
# punctuation mark become separate tokens.
_RAW_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text, variant):
    if variant == "preprocessed":
        return str(text).split()
    return _RAW_TOKEN_RE.findall(str(text))


def build_vocab(texts, variant, min_freq=2, max_size=None):
    """Vocabulary from TRAINING texts only. <PAD>=0, <UNK>=1."""
    cnt = Counter()
    for t in texts:
        cnt.update(tokenize(t, variant))
    items = [(w, c) for w, c in cnt.items() if c >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if max_size:
        items = items[: max_size - 2]
    vocab = {PAD: PAD_ID, UNK: UNK_ID}
    for w, _ in items:
        vocab[w] = len(vocab)
    return vocab


def encode(text, vocab, variant, max_len):
    ids = [vocab.get(t, UNK_ID) for t in tokenize(text, variant)][:max_len]
    return ids if ids else [UNK_ID]


# ----------------------------------------------------------------------------- data
class SeqDataset:
    def __init__(self, ids, labels):
        self.ids, self.labels = ids, np.asarray(labels, dtype=np.float32)

    def __len__(self):
        return len(self.ids)


def collate(ids_list, device="cpu"):
    lens = torch.tensor([len(x) for x in ids_list])
    T = int(lens.max())
    x = torch.zeros(len(ids_list), T, dtype=torch.long)
    for i, s in enumerate(ids_list):
        x[i, : len(s)] = torch.tensor(s)
    return x.to(device), lens.to(device)


def batches(ds, batch_size, shuffle, seed=0, device="cpu"):
    """Length-bucketed batches (much less padding => much faster for a hand-written RNN loop)."""
    n = len(ds)
    rng = np.random.RandomState(seed)
    if shuffle:
        idx = rng.permutation(n)
        chunk = batch_size * 50                       # sort by length inside big random chunks
        idx = np.concatenate([sorted(idx[i:i + chunk], key=lambda j: len(ds.ids[j]))
                              for i in range(0, n, chunk)])
        bl = [idx[i:i + batch_size] for i in range(0, n, batch_size)]
        rng.shuffle(bl)
    else:
        idx = sorted(range(n), key=lambda j: len(ds.ids[j]))
        bl = [idx[i:i + batch_size] for i in range(0, n, batch_size)]
    for b in bl:
        x, l = collate([ds.ids[j] for j in b], device)
        y = torch.tensor(ds.labels[b], device=device)
        yield x, l, y, b


# ----------------------------------------------------------------------------- model
class ManualRNNCell(nn.Module):
    """Elman cell written from scratch:  h_t = tanh(x_t W_xh + h_{t-1} W_hh + b)."""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_xh = nn.Parameter(torch.empty(input_size, hidden_size))
        self.W_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.b_h = nn.Parameter(torch.zeros(hidden_size))
        nn.init.xavier_uniform_(self.W_xh)
        nn.init.orthogonal_(self.W_hh)          # orthogonal recurrent weights help against vanishing grads

    def forward(self, xw_t, h):                 # xw_t = x_t @ W_xh  (pre-computed for all t)
        return torch.tanh(xw_t + h @ self.W_hh + self.b_h)


class RNNClassifier(nn.Module):
    """Embedding -> (manual) RNN layer(s) -> last real hidden state -> dropout -> MLP head -> logit."""
    def __init__(self, vocab_size, emb_dim=128, hidden_size=128, num_layers=1,
                 dropout=0.3, head_hidden=64):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, emb_dim=emb_dim, hidden_size=hidden_size,
                        num_layers=num_layers, dropout=dropout, head_hidden=head_hidden)
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)   # trainable
        self.cells = nn.ModuleList([ManualRNNCell(emb_dim if i == 0 else hidden_size, hidden_size)
                                    for i in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, head_hidden)
        self.out = nn.Linear(head_hidden, 1)                                     # binary logit

    def forward(self, x, lengths):
        B, T = x.shape
        mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).float()   # 1 = real token
        seq = self.drop(self.embedding(x))                                              # (B,T,E)
        for cell in self.cells:
            xw = seq @ cell.W_xh                                                        # one big matmul
            h = torch.zeros(B, cell.hidden_size, device=x.device)
            outs = []
            for t in range(T):
                h_new = cell(xw[:, t], h)
                m = mask[:, t:t + 1]
                h = m * h_new + (1 - m) * h        # padded steps do NOT change h  => h = last REAL token state
                outs.append(h)
            seq = torch.stack(outs, 1)
        last = self.drop(h)
        return self.out(self.drop(F.relu(self.fc1(last)))).squeeze(-1)                 # raw logit

    @torch.no_grad()
    def predict_proba(self, x, lengths):
        return torch.sigmoid(self.forward(x, lengths))


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, ds, batch_size=128, device="cpu", return_preds=False):
    model.eval()
    loss_sum, n = 0.0, 0
    probs = np.zeros(len(ds), dtype=np.float32)
    for x, l, y, b in batches(ds, batch_size, False, device=device):
        logit = model(x, l)
        loss_sum += F.binary_cross_entropy_with_logits(logit, y, reduction="sum").item()
        probs[b] = torch.sigmoid(logit).cpu().numpy()
        n += len(b)
    acc = float(((probs >= THRESHOLD).astype(np.float32) == ds.labels).mean())
    return (loss_sum / n, acc, probs) if return_preds else (loss_sum / n, acc)


def train_run(cfg, train_ds, val_ds, vocab_size, ckpt_dir, device="cpu", log=print, vocab_path=None):
    """One experiment. Saves a checkpoint EVERY epoch; best chosen on validation accuracy
    (ties broken by lower val loss). Returns (history list, summary dict)."""
    set_seed(cfg["seed"])
    os.makedirs(ckpt_dir, exist_ok=True)
    model = RNNClassifier(vocab_size, cfg["emb_dim"], cfg["hidden_size"], cfg.get("num_layers", 1),
                          cfg["dropout"], cfg.get("head_hidden", 64)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    n_params = sum(p.numel() for p in model.parameters())
    hist, best, best_ep, t0 = [], (-1, 9e9), -1, time.time()
    patience, bad = cfg.get("patience", 3), 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); te = time.time()
        run_loss, run_ok, n = 0.0, 0, 0
        for x, l, y, _ in batches(train_ds, cfg["batch_size"], True, seed=cfg["seed"] * 1000 + ep, device=device):
            opt.zero_grad()
            logit = model(x, l)
            loss = F.binary_cross_entropy_with_logits(logit, y)       # BCE (+sigmoid, numerically stable)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0))   # exploding-gradient guard
            opt.step()
            run_loss += loss.item() * len(y); n += len(y)
            run_ok += ((torch.sigmoid(logit) >= THRESHOLD).float() == y).sum().item()
        vl, va = evaluate(model, val_ds, device=device)
        rec = dict(epoch=ep, train_loss=run_loss / n, train_acc=run_ok / n, val_loss=vl, val_acc=va,
                   epoch_time_s=time.time() - te, elapsed_s=time.time() - t0)
        hist.append(rec)
        path = os.path.join(ckpt_dir, f"epoch_{ep:02d}.pt")
        torch.save(dict(model_state=model.state_dict(), model_cfg=model.cfg, run_cfg=cfg,
                        epoch=ep, metrics=rec, vocab_path=vocab_path, threshold=THRESHOLD), path)
        if (va, -vl) > (best[0], -best[1]):
            best, best_ep = (va, vl), ep
            shutil.copyfile(path, os.path.join(ckpt_dir, "best.pt"))
            bad = 0
        else:
            bad += 1
        log(f"  ep{ep:02d} train {rec['train_loss']:.4f}/{rec['train_acc']:.4f}  "
            f"val {vl:.4f}/{va:.4f}  ({rec['epoch_time_s']:.0f}s){'  *best' if best_ep == ep else ''}")
        if bad >= patience:
            log(f"  early stop (no val improvement for {patience} epochs)")
            break
    summary = dict(best_epoch=best_ep, best_val_acc=best[0], best_val_loss=best[1],
                   epochs_run=len(hist), total_train_time_s=time.time() - t0, n_params=n_params)
    return hist, summary


# ----------------------------------------------------------------------------- inference (used by M6 / M7)
def load_checkpoint(ckpt_path, vocab_path=None, device="cpu"):
    """Loads model + the matching vocabulary + variant. Returns a dict used by predict_text()."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)   # tensors + plain dicts only
    model = RNNClassifier(**ck["model_cfg"]).to(device)
    model.load_state_dict(ck["model_state"]); model.eval()
    vp = vocab_path or ck.get("vocab_path")
    with open(vp, "r", encoding="utf-8") as f:      # JSON vocab (no pickle -> no code execution risk)
        vocab = json.load(f)
    return dict(model=model, vocab=vocab, variant=ck["run_cfg"]["variant"],
                max_len=ck["run_cfg"]["max_len"], threshold=ck.get("threshold", THRESHOLD), device=device)


_PREP = {}


def preprocess_like_m1(text):
    """EXACT M1 preprocessing (lowercase, strip punctuation, drop stop-words, WordNet lemma)."""
    import string
    if not _PREP:
        import nltk
        for r in ("stopwords", "wordnet", "omw-1.4"):
            nltk.download(r, quiet=True)
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        _PREP["sw"], _PREP["lem"] = set(stopwords.words("english")), WordNetLemmatizer()
    t = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    toks = [w for w in re.findall(r"[a-z]+", t) if w not in _PREP["sw"]]
    return " ".join(_PREP["lem"].lemmatize(w) for w in toks)


@torch.no_grad()
def predict_text(text, bundle):
    """Returns dict(label=0/1, label_name, ai_probability).  Raw text is accepted for both variants;
    for 'preprocessed' checkpoints the M1 preprocessing is applied internally."""
    t = preprocess_like_m1(text) if bundle["variant"] == "preprocessed" else text
    ids = encode(t, bundle["vocab"], bundle["variant"], bundle["max_len"])
    x, l = collate([ids], bundle["device"])
    p = float(bundle["model"].predict_proba(x, l)[0])
    lab = int(p >= bundle["threshold"])
    return {"label": lab, "label_name": "AI-generated" if lab else "Human", "ai_probability": p}


# ----------------------------------------------------------------------------- experiment runner (M2)
MAX_LEN = {"raw": 256, "preprocessed": 200}     # ~95th percentile lengths (raw tokens incl. punctuation)
FILES = {"raw": ("{s}_raw.csv", "raw_text"), "preprocessed": ("{s}_preprocessed.csv", "preprocessed_text")}


def load_variant(data_dir, variant, out_dir, splits=("train", "validation")):
    """Returns (vocab, {split: SeqDataset}). The TEST split is never loaded during training/selection.
    preprocessed -> M1's vocab.json (train-only);  raw -> built here from train_raw.csv (train-only)."""
    pat, col = FILES[variant]
    dfs = {s: pd.read_csv(os.path.join(data_dir, pat.format(s=s))) for s in splits}
    vpath = os.path.join(out_dir, "vocab", f"rnn_vocab_{variant}.json")
    os.makedirs(os.path.dirname(vpath), exist_ok=True)
    if variant == "preprocessed":
        shutil.copyfile(os.path.join(data_dir, "vocab.json"), vpath)          # M1 hand-off vocab
    elif not os.path.exists(vpath):
        json.dump(build_vocab(dfs["train"][col], "raw", min_freq=2, max_size=30000),
                  open(vpath, "w", encoding="utf-8"))
    vocab = json.load(open(vpath, encoding="utf-8"))
    ml = MAX_LEN[variant]
    ds = {s: SeqDataset([encode(t, vocab, variant, ml) for t in d[col]], d["label"].values) for s, d in dfs.items()}
    return vocab, ds, vpath


def make_grid(variant, lrs=(3e-3, 1e-3, 3e-4), dropouts=(0.3, 0.5), base=None):
    base = base or dict(seed=42, emb_dim=128, hidden_size=128, num_layers=1, head_hidden=64,
                        batch_size=64, epochs=8, patience=3, clip=1.0)
    runs = []
    for lr in lrs:
        for dp in dropouts:
            runs.append({**base, "variant": variant, "max_len": MAX_LEN[variant], "lr": lr, "dropout": dp,
                         "group": "lr_x_dropout"})
    return runs


def run_name(c):
    return f"rnn_{c['variant']}_lr{c['lr']:g}_dp{c['dropout']:g}_h{c['hidden_size']}"


def run_experiments(variant, data_dir, out_dir, extra_hidden=(64, 256), log=print, **grid_kw):
    """Resumable: finished runs (present in results CSV) are skipped. Stage 2 = hidden-size
    ablation around the best stage-1 config (chosen on VALIDATION accuracy only)."""
    vocab, ds, vpath = load_variant(data_dir, variant, out_dir)
    res_csv = os.path.join(out_dir, "results", f"rnn_results_{variant}.csv")
    his_csv = os.path.join(out_dir, "results", f"rnn_history_{variant}.csv")
    os.makedirs(os.path.dirname(res_csv), exist_ok=True)

    def done():
        return set(pd.read_csv(res_csv)["run_id"]) if os.path.exists(res_csv) else set()

    def do(cfg):
        rid = run_name(cfg)
        if rid in done():
            log(f"[skip] {rid}"); return
        log(f"[run ] {rid}")
        ck = os.path.join(out_dir, "checkpoints", rid)
        hist, s = train_run(cfg, ds["train"], ds["validation"], len(vocab), ck, log=log,
                            vocab_path=os.path.relpath(vpath, out_dir))
        row = {"model": "RNN", "run_id": rid, **{k: cfg[k] for k in
               ("variant", "group", "lr", "dropout", "hidden_size", "emb_dim", "batch_size", "max_len", "clip", "seed")},
               "vocab_size": len(vocab), **s, "final_train_loss": hist[-1]["train_loss"],
               "final_train_acc": hist[-1]["train_acc"], "best_ckpt": os.path.join("checkpoints", rid, "best.pt")}
        pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not os.path.exists(res_csv), index=False)
        pd.DataFrame([{"run_id": rid, "variant": variant, "lr": cfg["lr"], "dropout": cfg["dropout"],
                       "hidden_size": cfg["hidden_size"], **h} for h in hist]).to_csv(
            his_csv, mode="a", header=not os.path.exists(his_csv), index=False)

    stage1 = make_grid(variant, **grid_kw)
    for c in stage1:
        do(c)
    r = pd.read_csv(res_csv)
    r = r[(r.variant == variant) & (r.group == "lr_x_dropout")].sort_values(
        ["best_val_acc", "best_val_loss"], ascending=[False, True])
    best = r.iloc[0]
    for h in extra_hidden:
        c = {**stage1[0], "lr": float(best.lr), "dropout": float(best.dropout), "hidden_size": h, "group": "hidden_size"}
        do(c)
