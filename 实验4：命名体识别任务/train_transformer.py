import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import pickle
from collections import defaultdict

ENGLISH_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
CHINESE_TAGS = [
    'O',
    'B-NAME', 'M-NAME', 'E-NAME', 'S-NAME',
    'B-CONT', 'M-CONT', 'E-CONT', 'S-CONT',
    'B-EDU', 'M-EDU', 'E-EDU', 'S-EDU',
    'B-TITLE', 'M-TITLE', 'E-TITLE', 'S-TITLE',
    'B-ORG', 'M-ORG', 'E-ORG', 'S-ORG',
    'B-RACE', 'M-RACE', 'E-RACE', 'S-RACE',
    'B-PRO', 'M-PRO', 'E-PRO', 'S-PRO',
    'B-LOC', 'M-LOC', 'E-LOC', 'S-LOC'
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def read_data(file_path, valid_tags):
    with open(file_path, 'r', encoding = 'utf-8') as f:
        lines = f.readlines()
    sentences = []
    current_sentence = []
    for line in lines:
        line = line.strip()
        if line:
            parts = line.split()
            if len(parts) == 2:
                word, tag = parts
                if tag in valid_tags:
                    current_sentence.append((word, tag))
        else:
            if current_sentence:
                sentences.append(current_sentence)
                current_sentence = []
    if current_sentence:
        sentences.append(current_sentence)
    return sentences

def build_transition_matrix(sentences, tags, tag_to_index, smoothing = 1e-10):
    T = len(tags)
    transition_counts = np.zeros((T, T))
    for sentence in sentences:
        tags_seq = [tag for _, tag in sentence]
        for t in range(len(tags_seq) - 1):
            current_tag = tags_seq[t]
            next_tag = tags_seq[t + 1]
            i = tag_to_index[current_tag]
            j = tag_to_index[next_tag]
            transition_counts[i, j] = transition_counts[i, j] + 1
    transition_matrix = np.zeros((T, T))
    for i in range(T):
        total = np.sum(transition_counts[i])
        if total > 0:
            transition_matrix[i] = transition_counts[i] / total
        else:
            transition_matrix[i] = np.ones(T) / T
        transition_matrix[i] = np.where(transition_matrix[i] == 0, smoothing, transition_matrix[i])
    for i in range(T):
        transition_matrix[i] = transition_matrix[i] / np.sum(transition_matrix[i])
    return transition_matrix

def build_vocab(sentences, min_freq = 1):
    word_count = defaultdict(int)
    for sentence in sentences:
        for word, _ in sentence:
            word_count[word] = word_count[word] + 1
    vocab = [word for word, count in word_count.items() if count >= min_freq]
    vocab = ['<PAD>', '<UNK>'] + vocab
    word_to_index = {word: idx for idx, word in enumerate(vocab)}
    return word_to_index

def build_char_vocab(sentences, min_freq = 1):
    char_count = defaultdict(int)
    for sentence in sentences:
        for word, _ in sentence:
            for char in word:
                char_count[char] = char_count[char] + 1
    char_vocab = [char for char, count in char_count.items() if count >= min_freq]
    char_vocab = ['<PAD>', '<UNK>'] + char_vocab
    char_to_index = {char: idx for idx, char in enumerate(char_vocab)}
    return char_to_index

def build_tag_to_index(tags):
    return {tag: idx for idx, tag in enumerate(tags)}

class NERDataset(Dataset):
    def __init__(self, sentences, word_to_index, char_to_index, tag_to_index):
        self.sentences = sentences
        self.word_to_index = word_to_index
        self.char_to_index = char_to_index
        self.tag_to_index = tag_to_index

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        words = [word for word, _ in sentence]
        tags = [tag for _, tag in sentence]
        word_indices = [self.word_to_index.get(word, self.word_to_index['<UNK>']) for word in words]
        char_indices = [[self.char_to_index.get(char, self.char_to_index['<UNK>']) for char in word] for word in words]
        tag_indices = [self.tag_to_index[tag] for tag in tags]
        return torch.tensor(word_indices), char_indices, torch.tensor(tag_indices)

def collate_fn(batch):
    words, chars, tags = zip(*batch)
    max_len = max(len(w) for w in words)
    max_char_len = max(max(len(c) for c in char_seq) for char_seq in chars)
    padded_words = [torch.cat([w, torch.zeros(max_len - len(w), dtype=torch.long)]) for w in words]
    padded_tags = [torch.cat([t, torch.full((max_len - len(t),), -1, dtype=torch.long)]) for t in tags]
    padded_chars = []
    for char_seq in chars:
        padded_char_seq = [c + [0] * (max_char_len - len(c)) for c in char_seq]
        padded_char_seq = padded_char_seq + [[0] * max_char_len] * (max_len - len(char_seq))
        padded_chars.append(padded_char_seq)
    return torch.stack(padded_words), torch.tensor(padded_chars), torch.stack(padded_tags)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len = 5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype = torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class TransformerNER(nn.Module):
    def __init__(self, vocab_size, char_vocab_size, tagset_size, d_model = 256, nhead = 8, num_layers = 2, dim_feedforward = 512, dropout = 0.1, char_dim = 50, char_cnn_filters = 50):
        super(TransformerNER, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model - char_dim)
        self.char_embedding = nn.Embedding(char_vocab_size, char_dim)
        self.char_cnn = nn.Conv1d(char_dim, char_dim, kernel_size = 3, padding = 1)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, tagset_size)
        self.char_dim = char_dim

    def forward(self, x, chars, mask = None):
        word_embeds = self.embedding(x)
        batch_size, seq_len, max_char_len = chars.size()
        char_embeds = self.char_embedding(chars)
        char_embeds = char_embeds.view(batch_size * seq_len, max_char_len, -1)
        char_embeds = char_embeds.permute(0, 2, 1)
        char_features = self.char_cnn(char_embeds)
        char_features = torch.max(char_features, dim = 2)[0]
        char_features = char_features.view(batch_size, seq_len, -1)
        x = torch.cat([word_embeds, char_features], dim = 2)
        x = x * np.sqrt(self.embedding.embedding_dim + self.char_dim)
        x = self.pos_encoder(x)
        x = x.permute(1, 0, 2)
        output = self.transformer_encoder(x, src_key_padding_mask = mask)
        output = output.permute(1, 0, 2)
        logits = self.fc(output)
        return logits

def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for words, chars, tags in dataloader:
        words = words.to(device)
        chars = chars.to(device)
        tags = tags.to(device)
        mask = (words == 0)
        optimizer.zero_grad()
        logits = model(words, chars, mask)
        loss = criterion(logits.view(-1, logits.size(-1)), tags.view(-1))
        loss.backward()
        optimizer.step()
        total_loss = total_loss + loss.item()
    return total_loss / len(dataloader)

def main(dataset_dir, lang):
    tags = ENGLISH_TAGS if lang == "English" else CHINESE_TAGS
    train_file = os.path.join(dataset_dir, "train.txt")
    output_file = f"{lang}_transformer.pkl"
    train_sentences = read_data(train_file, tags)
    word_to_index = build_vocab(train_sentences, min_freq = 1)
    char_to_index = build_char_vocab(train_sentences, min_freq = 1)
    tag_to_index = build_tag_to_index(tags)
    transition_matrix = build_transition_matrix(train_sentences, tags, tag_to_index)
    dataset = NERDataset(train_sentences, word_to_index, char_to_index, tag_to_index)
    dataloader = DataLoader(dataset, batch_size = 32, shuffle = True, collate_fn = collate_fn)
    vocab_size = len(word_to_index)
    char_vocab_size = len(char_to_index)
    tagset_size = len(tags)
    model = TransformerNER(vocab_size, char_vocab_size, tagset_size).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index = -1)
    optimizer = optim.Adam(model.parameters(), lr = 0.001)
    for epoch in range(10):
        loss = train(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch + 1}, Loss: {loss}")
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'word_to_index': word_to_index,
        'char_to_index': char_to_index,
        'tag_to_index': tag_to_index,
        'transition_matrix': transition_matrix
    }
    with open(output_file, 'wb') as f:
        pickle.dump(checkpoint, f)
    print(f"Model, vocabulary, and transition matrix saved to {output_file}")

main("NER/English", lang = "English")
main("NER/Chinese", lang = "Chinese")