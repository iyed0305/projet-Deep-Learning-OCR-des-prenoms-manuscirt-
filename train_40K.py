# OCR Train 40K — CNN Encoder + GRU Decoder 
# GPU OBLIGATOIRE
# Epochs = 17 (meilleur compromis avant plateau validation)
# Data:
#   - Train: 40000.npz
#   - Val:   val_5000.npz
# Sorties:
#   loss_curve_40k_v2_17ep.png
#   acc_curve_40k_v2_17ep.png
#   pred_grid_val_40k_v2_17ep.png
#   pred_grid_train_40k_v2_17ep.png
#   model_40k_v2_17ep.pt

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

VOCAB_STR = "abcdefghijklmnopqrstuvwxyz "
PAD_ID = len(VOCAB_STR)
BOS_ID = PAD_ID + 1
EOS_ID = PAD_ID + 2
VOCAB_SIZE = EOS_ID + 1

ID2CHAR = {i: c for i, c in enumerate(VOCAB_STR)}
ID2CHAR[PAD_ID] = ""
ID2CHAR[BOS_ID] = ""
ID2CHAR[EOS_ID] = ""

def decode_ids(ids):
    out = []
    for t in ids:
        t = int(t)
        if t == EOS_ID:
            break
        out.append(ID2CHAR.get(t, ""))
    return "".join(out).strip()

# DATA

def load_npz(path):
    data = np.load(path)
    return data["images"], data["labels"]


class OCRDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(self.labels[i]).long()
        return x, y

# MODEL

class CNNEncoder(nn.Module):
    def __init__(self, enc_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, (3, 5), padding=(1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, (3, 5), padding=(1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, enc_dim)

    def forward(self, x):
        x = self.net(x)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        return self.fc(x)


class OCRSeq2Seq(nn.Module):
    def __init__(self, emb_dim=128, hidden=256, layers=2):
        super().__init__()
        self.encoder = CNNEncoder()
        self.emb = nn.Embedding(VOCAB_SIZE, emb_dim)
        self.init_h = nn.Linear(256, layers * hidden)
        self.gru = nn.GRU(emb_dim, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, VOCAB_SIZE)
        self.layers = layers
        self.hidden = hidden

    def _init_hidden(self, z):
        B = z.size(0)
        h = self.init_h(z).view(B, self.layers, self.hidden)
        return h.permute(1, 0, 2).contiguous()

    def forward(self, x, y_in):
        z = self.encoder(x)
        h0 = self._init_hidden(z)
        emb = self.emb(y_in)
        out, _ = self.gru(emb, h0)
        return self.fc(out)

    @torch.no_grad()
    def greedy_decode(self, x, max_len):
        self.eval()
        z = self.encoder(x)
        h = self._init_hidden(z)
        B = x.size(0)
        cur = torch.full((B,), BOS_ID, device=x.device)
        preds = []

        for _ in range(max_len):
            emb = self.emb(cur).unsqueeze(1)
            out, h = self.gru(emb, h)
            nxt = torch.argmax(self.fc(out[:, -1]), dim=-1)
            preds.append(nxt.unsqueeze(1))
            cur = nxt

        return torch.cat(preds, dim=1).cpu()

# TRAIN / VAL

def loss_fn(logits, y):
    B, T, V = logits.shape
    return F.cross_entropy(
        logits.reshape(B * T, V),
        y.reshape(B * T),
        ignore_index=PAD_ID
    )


def acc_fn(logits, y):
    pred = logits.argmax(dim=-1)
    mask = y != PAD_ID
    return ((pred == y) & mask).sum().item() / mask.sum().item()

# MAIN

def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA requis")

    device = "cuda"
    torch.backends.cudnn.benchmark = True

    epochs = 17
    batch_size = 32
    lr = 1e-3

    Xtr, Ytr = load_npz("40000.npz")
    Xva, Yva = load_npz("val_5000.npz")

    train_loader = DataLoader(OCRDataset(Xtr, Ytr), batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(OCRDataset(Xva, Yva), batch_size, shuffle=False, pin_memory=True)

    model = OCRSeq2Seq().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    tr_l, va_l, tr_a, va_a = [], [], [], []

    for e in range(epochs):
        model.train()
        tl, ta = 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            logits = model(x, y[:, :-1])
            loss = loss_fn(logits, y[:, 1:])
            loss.backward()
            optim.step()
            tl += loss.item()
            ta += acc_fn(logits.detach(), y[:, 1:])

        model.eval()
        vl, va = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x, y[:, :-1])
                vl += loss_fn(logits, y[:, 1:]).item()
                va += acc_fn(logits, y[:, 1:])

        tr_l.append(tl / len(train_loader))
        va_l.append(vl / len(val_loader))
        tr_a.append(ta / len(train_loader))
        va_a.append(va / len(val_loader))

        print(
            f"epoch {e:03d} | "
            f"train_loss={tr_l[-1]:.4f} | val_loss={va_l[-1]:.4f} | "
            f"train_acc={tr_a[-1]:.4f} | val_acc={va_a[-1]:.4f}"
        )

    torch.save(model.state_dict(), "model_40k_v2_17ep.pt")
    print("Saved: model_40k_v2_17ep.pt")


if __name__ == "__main__":
    main()