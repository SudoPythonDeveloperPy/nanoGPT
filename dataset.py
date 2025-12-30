import torch

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, text, vocab, block_size=64):
        self.text = text
        self.idx2tok = vocab
        self.tok2idx = {c:i for i,c in enumerate(vocab)}
        self.block_size = block_size

        self.data = torch.tensor([self.tok2idx[c] for c in text], dtype=torch.long)

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]
