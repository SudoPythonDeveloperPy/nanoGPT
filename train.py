import torch
from torch.utils.data import DataLoader
from model import TinyGPT
from dataset import SimpleDataset

# текст для обучения
text = "hello world " * 1000
vocab = sorted(list(set(text)))

dataset = SimpleDataset(text, vocab)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = TinyGPT(vocab_size=len(vocab))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(10):
    total_loss = 0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch} loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "tiny_gpt.pt")