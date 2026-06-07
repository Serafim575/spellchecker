import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import random


# Генерация датасета через шаблоны 

subjects = ["нейронная сеть", "модель", "алгоритм", "система", "программа",
            "рекуррентная сеть", "двунаправленная сеть", "искусственный интеллект",
            "машинное обучение", "датасет"]
verbs = ["анализирует", "обрабатывает", "исправляет", "предсказывает", "использует",
         "обучает", "генерирует", "распознает", "классифицирует", "оптимизирует"]
objects = ["текстовые данные", "последовательности символов", "опечатки пользователей",
           "русский текст", "входные данные", "скрытые признаки", "ошибки в словах",
           "текстовые документы", "символьные последовательности", "обучающую выборку"]

clean_texts = []
for s in subjects:
    for v in verbs:
        for o in objects:
            clean_texts.append(f"{s} {v} {o}")

expanded = []
for _ in range(20):
    expanded.extend(clean_texts)
clean_texts = expanded
print(f"Сгенерировано чистых предложений: {len(clean_texts)}")

# Функция внесения опечаток 
def add_typos(word, prob=0.5):
    if random.random() > prob or len(word) < 2:
        return word
    alphabet = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
    chars = list(word)
    typo = random.choice(['delete', 'replace', 'swap', 'insert'])
    pos = random.randint(0, len(chars)-1)
    if typo == 'delete' and len(chars) > 1:
        del chars[pos]
    elif typo == 'replace':
        chars[pos] = random.choice(alphabet)
    elif typo == 'swap' and len(chars) > 1:
        if pos == len(chars)-1:
            pos -= 1
        chars[pos], chars[pos+1] = chars[pos+1], chars[pos]
    elif typo == 'insert':
        chars.insert(pos, random.choice(alphabet))
    return ''.join(chars)

def corrupt_text(text, prob=0.4):
    return ' '.join(add_typos(w, prob) for w in text.split())

data = []
for t in clean_texts:
    data.append((corrupt_text(t, 0.4), t))
print(f"Создано пар (шумный -> чистый): {len(data)}")


# Словарь символов

alphabet = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя '
additional = '.,!?;:0123456789'
chars = sorted(set(alphabet + additional))
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for ch, i in char2idx.items()}
vocab_size = len(chars)
print(f"Словарь символов: {vocab_size}")

def text_to_seq(text, max_len=60):
    seq = [char2idx.get(ch, char2idx[' ']) for ch in text.lower()]
    if len(seq) > max_len:
        seq = seq[:max_len]
    else:
        seq += [char2idx[' ']] * (max_len - len(seq))
    return torch.tensor(seq, dtype=torch.long)

max_len = 60
X, Y = [], []
for noisy, clean in data:
    X.append(text_to_seq(noisy, max_len))
    Y.append(text_to_seq(clean, max_len))
X = torch.stack(X)
Y = torch.stack(Y)

X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)

# DataLoader

class TypoDataset(Dataset):
    def __init__(self, X, Y):
        self.X, self.Y = X, Y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.Y[i]

batch_size = 64
train_loader = DataLoader(TypoDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TypoDataset(X_val, Y_val), batch_size=batch_size, shuffle=False)


# Модель 

class SpellCheckerNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hid_dim*2, vocab_size)
    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        return self.fc(x)

emb_dim, hid_dim = 128, 256
model = SpellCheckerNN(vocab_size, emb_dim, hid_dim)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
epochs = 20

# Обучение

train_losses, val_losses, val_accs = [], [], []
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        out = model(bx)
        loss = criterion(out.view(-1, vocab_size), by.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    model.eval()
    total_val_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            out = model(bx)
            loss = criterion(out.view(-1, vocab_size), by.view(-1))
            total_val_loss += loss.item()
            preds = out.argmax(dim=-1)
            correct += (preds == by).sum().item()
            total += by.numel()
    avg_val_loss = total_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    acc = correct / total
    val_accs.append(acc)
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.4f}")


# Графики

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
plt.plot(range(1, epochs+1), val_losses, label='Val Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.title('Loss'); plt.grid(True)
plt.savefig('loss_plot.png')
plt.subplot(1,2,2)
plt.plot(range(1, epochs+1), val_accs, label='Val Accuracy', color='green')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.title('Accuracy'); plt.grid(True)
plt.savefig('accuracy_plot.png')
plt.show()


# Примеры из валидации 

model.eval()
print("\nПримеры исправления из валидационной выборки:")
with torch.no_grad():
    for i in range(5):
        bx, by = X_val[i:i+1], Y_val[i:i+1]
        bx, by = bx.to(device), by.to(device)
        out = model(bx)
        pred = out.argmax(dim=-1).squeeze().cpu().numpy()
        inp = ''.join(idx2char[idx] for idx in bx.squeeze().cpu().numpy()).strip()
        pred_str = ''.join(idx2char[idx] for idx in pred).strip()
        true_str = ''.join(idx2char[idx] for idx in by.squeeze().cpu().numpy()).strip()
        print(f"Было:      {inp}")
        print(f"Исправлено: {pred_str}")
        print(f"Ожидалось:  {true_str}\n")

# ручные примеры 
test_manual = [
    ("модель анлизирует данные", "модель анализирует данные"),
    ("алгоритм исправлят опечатки", "алгоритм исправляет опечатки")
]
print("Ручные тесты (гарантированные опечатки):")
for corrupted, correct in test_manual:
    seq = text_to_seq(corrupted, max_len).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(seq).argmax(dim=-1).squeeze().cpu().numpy()
    decoded = ''.join(idx2char[idx] for idx in pred).strip()
    print(f"Было:      {corrupted}")
    print(f"Исправлено: {decoded}")
    print(f"Ожидалось:  {correct}\n")

print(f"Итоговая точность на валидации: {val_accs[-1]*100:.2f}%")