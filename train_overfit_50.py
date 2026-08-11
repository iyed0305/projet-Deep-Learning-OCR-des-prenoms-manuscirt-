# OCR Overfit 50   CNN Encoder + GRU Decoder 
# Split: 46 train / 4 val
# Inference: GREEDY
# + Train/Val loss + Train/Val accuracy 


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt

# ÉTAPE 0 — Vocab (identique à prepare.py)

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

# ÉTAPE 1 — Charger .npz

def load_npz(npz_path: str):
    data = np.load(npz_path)
    assert "images" in data.files and "labels" in data.files, f"Clés trouvées: {data.files}"
    return data["images"], data["labels"]

# ÉTAPE 2 — Dataset

class OCRDataset(Dataset):
    def __init__(self, images_np: np.ndarray, labels_np: np.ndarray):
        self.images = images_np
        self.labels = labels_np

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = self.images[i]  # uint8 (H,W,3)
        y = self.labels[i]  # uint8 (T,)
        x = torch.from_numpy(x).permute(2, 0, 1).float() / 255.0  # (3,H,W)
        y = torch.from_numpy(y).long()  # (T,)
        return x, y

# ÉTAPE 3 — Encoder CNN (image -> vecteur)

class CNNEncoder(nn.Module):
    def __init__(self, enc_dim=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(3, 5), padding=(1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=(3, 5), padding=(1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(256, enc_dim)

    def forward(self, x):
        f = self.features(x)
        p = self.pool(f).squeeze(-1).squeeze(-1)
        z = self.proj(p)
        return z

# ÉTAPE 4 — Modèle : CNN -> h0 ; GRU ne voit que les tokens

class OCRSeq2Seq(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, enc_dim=256, emb_dim=128, dec_hidden=256, dec_layers=2):
        super().__init__()
        self.encoder = CNNEncoder(enc_dim=enc_dim)

        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.init_h = nn.Linear(enc_dim, dec_layers * dec_hidden)

        self.gru = nn.GRU(
            input_size=emb_dim,       
            hidden_size=dec_hidden,
            num_layers=dec_layers,
            batch_first=True
        )
        self.classifier = nn.Linear(dec_hidden, vocab_size)

        self.dec_layers = dec_layers
        self.dec_hidden = dec_hidden

    def _init_hidden(self, enc_vec):
        B = enc_vec.size(0)
        h = self.init_h(enc_vec)  # (B, L*H)
        h = h.view(B, self.dec_layers, self.dec_hidden).permute(1, 0, 2).contiguous()
        return h

    def forward(self, x, y_in):
        enc_vec = self.encoder(x)          # (B,enc_dim)
        h0 = self._init_hidden(enc_vec)    # (L,B,H)
        emb = self.emb(y_in)               # (B,T-1,emb)
        out, _ = self.gru(emb, h0)         # (B,T-1,H)
        logits = self.classifier(out)      # (B,T-1,V)
        return logits

    @torch.no_grad()
    def greedy_decode(self, x, max_len, device):
        """
        Greedy + stop EOS
        """
        self.eval()
        x = x.to(device)
        enc_vec = self.encoder(x)
        h = self._init_hidden(enc_vec)

        B = x.size(0)
        cur = torch.full((B,), BOS_ID, dtype=torch.long, device=device)
        preds = []
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            emb = self.emb(cur).unsqueeze(1)        
            out, h = self.gru(emb, h)               
            logits = self.classifier(out[:, -1, :]) 
            nxt = torch.argmax(logits, dim=-1)      

            nxt = torch.where(finished, torch.tensor(EOS_ID, device=device), nxt)
            preds.append(nxt.unsqueeze(1))

            finished = finished | (nxt == EOS_ID)
            cur = nxt
            if finished.all():
                break

        return torch.cat(preds, dim=1).cpu()

# ÉTAPE 5 — Loss + Accuracy (ignore PAD)

def compute_loss_seq2seq(logits, y_out, pad_id=PAD_ID):
    B, Tm1, V = logits.shape
    return F.cross_entropy(
        logits.reshape(B * Tm1, V),
        y_out.reshape(B * Tm1),
        ignore_index=pad_id
    )

@torch.no_grad()
def compute_char_accuracy(logits, y_out, pad_id=PAD_ID):
    pred = torch.argmax(logits, dim=-1)
    mask = (y_out != pad_id)
    correct = (pred == y_out) & mask
    num_correct = correct.sum().item()
    num_total = mask.sum().item()
    return (num_correct / num_total) if num_total > 0 else 0.0

# ÉTAPE 6 — Train + Val

def run_one_epoch_train(model, loader, optimizer, device):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0

    for x, labels in loader:
        x = x.to(device)
        labels = labels.to(device)

        y_in = labels[:, :-1]
        y_out = labels[:, 1:]

        optimizer.zero_grad()
        logits = model(x, y_in)
        loss = compute_loss_seq2seq(logits, y_out)
        loss.backward()
        optimizer.step()

        acc = compute_char_accuracy(logits.detach(), y_out)

        total_loss += loss.item()
        total_acc += acc
        n += 1

    return total_loss / max(n, 1), total_acc / max(n, 1)


@torch.no_grad()
def run_one_epoch_val(model, loader, device):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0

    for x, labels in loader:
        x = x.to(device)
        labels = labels.to(device)

        y_in = labels[:, :-1]
        y_out = labels[:, 1:]

        logits = model(x, y_in)
        loss = compute_loss_seq2seq(logits, y_out)
        acc = compute_char_accuracy(logits, y_out)

        total_loss += loss.item()
        total_acc += acc
        n += 1

    return total_loss / max(n, 1), total_acc / max(n, 1)

# ÉTAPE 7 — Plots + Grids

def plot_curve(a, b, out_path, ylabel, label_a="train", label_b="val"):
    plt.figure()
    plt.plot(a, label=label_a)
    plt.plot(b, label=label_b)
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_prediction_grid(images_batch, gt_batch, pred_batch, out_path, max_items=8):
    B = min(images_batch.size(0), max_items)
    plt.figure(figsize=(12, 2.2 * B))

    for i in range(B):
        x = images_batch[i].permute(1, 2, 0).numpy()
        gt = decode_ids(gt_batch[i].numpy())
        pr = decode_ids(pred_batch[i].numpy())

        ax = plt.subplot(B, 1, i + 1)
        ax.imshow(x)
        ax.axis("off")
        ax.set_title(f"GT: {gt} | PRED: {pr}", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

# MAIN

def main():
    npz_path = "train_50.npz"

    epochs = 80
    lr = 2e-3
    batch_size = 16

    #  46 train / 4 val
    val_size = 4
    seed = 42

    images, labels = load_npz(npz_path)
    print("images:", images.shape, images.dtype)
    print("labels:", labels.shape, labels.dtype)
    print("Exemple label décodé:", decode_ids(labels[0]))

    ds = OCRDataset(images, labels)

    torch.manual_seed(seed)
    train_size = len(ds) - val_size  # 46
    train_ds, val_ds = random_split(ds, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    model = OCRSeq2Seq().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(epochs):
        tr_loss, tr_acc = run_one_epoch_train(model, train_loader, optimizer, device)
        va_loss, va_acc = run_one_epoch_val(model, val_loader, device)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"epoch {epoch:03d} | "
                f"train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
                f"train_acc={tr_acc:.4f} | val_acc={va_acc:.4f}"
            )

    plot_curve(train_losses, val_losses, "loss_curve_50_v2_original_46_4.png", ylabel="loss")
    print("Saved: loss_curve_50_v2_original_46_4.png")

    plot_curve(train_accs, val_accs, "acc_curve_50_v2_original_46_4.png", ylabel="accuracy")
    print("Saved: acc_curve_50_v2_original_46_4.png")

    # Grid sur VAL
    x_val, y_val = next(iter(val_loader))
    max_len = y_val.size(1) - 1
    pred_val = model.greedy_decode(x_val, max_len=max_len, device=device)
    save_prediction_grid(x_val, y_val, pred_val, out_path="pred_grid_val_50_v2_original_46_4.png", max_items=8)
    print("Saved: pred_grid_val_50_v2_original_46_4.png")

    # Grid sur TRAIN
    x_tr, y_tr = next(iter(train_loader))
    max_len_tr = y_tr.size(1) - 1
    pred_tr = model.greedy_decode(x_tr, max_len=max_len_tr, device=device)
    save_prediction_grid(x_tr, y_tr, pred_tr, out_path="pred_grid_train_50_v2_original_46_4.png", max_items=8)
    print("Saved: pred_grid_train_50_v2_original_46_4.png")

    torch.save(model.state_dict(), "model_overfit_50_v2_original_46_4.pt")
    print("Saved: model_overfit_50_v2_original_46_4.pt")


if __name__ == "__main__":
    main()