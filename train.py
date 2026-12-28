import json
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from core import *

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

df = clean(pd.read_csv("egypt_education_dataset.csv").drop_duplicates())
df["avg"] = df[ALL_SUBJECTS].mean(axis=1)
train, temp = train_test_split(df, test_size=0.3, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

# Batas kelas dihitung dari data latih saja
low, high = train["avg"].quantile([1/3, 2/3])
label = lambda d: ((d["avg"] > low).astype(int) + (d["avg"] > high).astype(int)).to_numpy()
y_train, y_val, y_test = label(train), label(val), label(test)

tok, model = tokenizer(), BertLSTM().to(device)
enc = encode(tok, to_text(train))
loader = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(y_train)),
                    batch_size=64, shuffle=True)
opt = torch.optim.AdamW([
    {"params": [p for p in model.bert.parameters() if p.requires_grad], "lr": 2e-5},
    {"params": list(model.lstm.parameters()) + list(model.head.parameters()), "lr": 1e-3}])
loss_fn = torch.nn.CrossEntropyLoss()

best, history = 0, []
for epoch in range(1, 7):
    model.train()
    total = 0
    for ids, mask, y in loader:
        opt.zero_grad()
        loss = loss_fn(model(ids.to(device), mask.to(device)), y.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item()
    f1 = f1_score(y_val, predict(model, tok, val).argmax(1), average="macro")
    history.append({"epoch": epoch, "loss": total / len(loader), "val_f1": f1})
    print(history[-1])
    if f1 > best:
        best = f1
        torch.save(model.trained_state(), "model.pt")

model.load_state_dict(torch.load("model.pt", map_location=device), strict=False)
pred = predict(model, tok, test).argmax(1)
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[FEATURES], y_train)
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "f1": f1_score(y_test, pred, average="macro"),
    "baseline_accuracy": accuracy_score(y_test, base.predict(test[FEATURES])),
    "report": classification_report(y_test, pred, target_names=LABELS, output_dict=True),
    "confusion": confusion_matrix(y_test, pred).tolist(),
    "history": history, "thresholds": [low, high],
    "n": [len(train), len(val), len(test)],
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(classification_report(y_test, pred, target_names=LABELS))
print("Baseline regresi logistik:", metrics["baseline_accuracy"])
