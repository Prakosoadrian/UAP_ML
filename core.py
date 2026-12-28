"""Preprocessing dan model yang dipakai bersama oleh train.py dan app.py."""
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

BERT = "bert-base-uncased"
MAX_LEN = 64
LABELS = ["Rendah", "Sedang", "Tinggi"]
FEATURES = [f"Subject_{i}" for i in range(1, 8)]      # input model
ALL_SUBJECTS = [f"Subject_{i}" for i in range(1, 11)]  # dasar label
PROFILE = ["Student Age", "Student year", "Father Degree", "Mother Degree", "Education Type"]

def clean(df):
    missing = [c for c in PROFILE + FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Kolom tidak ditemukan: " + ", ".join(missing))
    df = df.copy()
    degrees = ["Father Degree", "Mother Degree"]
    df[degrees] = df[degrees].fillna("Unknown")
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=PROFILE + FEATURES)
    df = df[df[FEATURES].apply(lambda s: s.between(0, 100)).all(axis=1)]
    return df.reset_index(drop=True)

def to_text(df):
    return [
        f"age {int(r['Student Age'])}, {r['Student year']}, program {r['Education Type']}, "
        f"father {r['Father Degree']}, mother {r['Mother Degree']}. scores "
        + " ".join(str(round(r[c])) for c in FEATURES)
        for r in df.to_dict("records")
    ]

def tokenizer():
    return AutoTokenizer.from_pretrained(BERT)

def encode(tok, texts):
    return tok(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")

class BertLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(BERT)
        for p in self.bert.parameters():
            p.requires_grad = False
        for p in self.bert.encoder.layer[-2:].parameters():  # fine-tune 2 lapisan akhir
            p.requires_grad = True
        self.lstm = nn.LSTM(768, 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, len(LABELS)))

    def forward(self, input_ids, attention_mask, **_):
        x = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        packed = nn.utils.rnn.pack_padded_sequence(
            x, attention_mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.head(torch.cat([h[0], h[1]], dim=1))

    def trained_state(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.cpu().clone() for k, v in self.state_dict().items() if k in keep}

@torch.no_grad()
def predict(model, tok, df, batch=64):
    model.eval()
    device = next(model.parameters()).device
    texts, out = to_text(df), []
    for i in range(0, len(texts), batch):
        enc = encode(tok, texts[i:i + batch]).to(device)
        out.append(model(**enc).softmax(1).cpu())
    return torch.cat(out).numpy()
