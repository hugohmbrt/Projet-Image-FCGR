import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

CORNERS = {"A": (0, 0), "C": (0, 1), "G": (1, 1), "T": (1, 0)}


def read_chromosome(path):
    """Plus longue séquence d'un fichier FASTA (le chromosome)."""
    sequences, name = {}, None
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                name = line[1:].strip()
                sequences[name] = []
            elif name is not None:
                sequences[name].append(line.strip().upper())
    sequences = {n: "".join(parts) for n, parts in sequences.items()}
    return max(sequences.values(), key=len)


def compute_fcgr(sequence, k):
    """Nombre d'occurrences de chaque k-mer, dans une image 2^k x 2^k."""
    size = 2 ** k
    counts = np.zeros((size, size))
    x, y, valid_in_a_row = 0, 0, 0
    for base in sequence:
        if base not in CORNERS:
            valid_in_a_row = 0
            continue
        cx, cy = CORNERS[base]
        x = ((x << 1) | cx) % size
        y = ((y << 1) | cy) % size
        valid_in_a_row += 1
        if valid_in_a_row >= k:
            counts[y, x] += 1
    return counts


def normalize(counts):
    """Fréquences relatives multipliées par 4^k : une case vaut 1 en moyenne."""
    counts = np.asarray(counts, dtype=np.float64)
    n_cells = counts.shape[-1] * counts.shape[-2]
    total = np.maximum(counts.sum(axis=(-2, -1), keepdims=True), 1)
    return (counts / total * n_cells).astype(np.float32)


def kmer_labels(k):
    """k-mer correspondant à chaque case de l'image (même convention que compute_fcgr)."""
    base_of = {v: b for b, v in CORNERS.items()}
    size = 2 ** k
    labels = np.empty((size, size), dtype=object)
    for row in range(size):
        for col in range(size):
            labels[row, col] = "".join(
                base_of[((col >> (k - 1 - j)) & 1, (row >> (k - 1 - j)) & 1)] for j in range(k))
    return labels


class SimpleCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def load_cnn(path, n_classes=3):
    model = SimpleCNN(n_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def predict(model, X, batch_size=512):
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            images = torch.from_numpy(X[start:start + batch_size]).unsqueeze(1)
            preds.append(model(images).argmax(dim=1).numpy())
    return np.concatenate(preds)


def scores(y_true, y_pred, classes, title=None):
    """Affiche accuracy, macro-F1 et F1 par genre ; renvoie la matrice de confusion."""
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    if title:
        print(f"--- {title} ---")
    print(f"Accuracy : {(np.asarray(y_pred) == np.asarray(y_true)).mean():.2%}")
    print(f"Macro-F1 : {f1.mean():.3f}")
    for genus, value in zip(classes, f1):
        print(f"  F1 {genus:15s} {value:.3f}")
    print()
    return cm


def plot_confusion(cm, classes, title):
    n = len(classes)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=45, ha="right")
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("genre prédit")
    ax.set_ylabel("vrai genre")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="proportion")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["test_loss"], label="test")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (entropie croisée)")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_acc"], label="train")
    axes[1].plot(history["epoch"], history["test_acc"], label="test")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    plt.tight_layout()
    plt.show()


def plot_examples(X, labels, titles, classes, n_per_genus=3):
    """Quelques images par genre, en log2(fréquence / fréquence uniforme)."""
    fig, axes = plt.subplots(len(classes), n_per_genus,
                             figsize=(3.5 * n_per_genus, 3.5 * len(classes)))
    for row, genus in enumerate(classes):
        indices = np.where(labels == row)[0][:n_per_genus]
        for col, i in enumerate(indices):
            ax = axes[row, col]
            im = ax.imshow(np.log2(X[i] + 1e-3), origin="lower", cmap="RdBu_r", vmin=-2, vmax=2,
                           interpolation="nearest")
            ax.set_title(titles[i], fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(genus, fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.6, label="log2(fréquence / uniforme)")
    plt.show()


def gc_content(X):
    """%GC lu dans l'image : les lignes impaires sont les k-mers qui finissent par C ou G."""
    return X[:, 1::2, :].sum(axis=(1, 2)) / X.sum(axis=(1, 2))
