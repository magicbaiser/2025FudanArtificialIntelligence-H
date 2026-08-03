import torch
import torch.nn as nn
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

def viterbi_decode(logits, transition, tags):
    n = logits.shape[0]
    T = len(tags)
    V = np.zeros((n, T))
    backpointer = np.zeros((n, T), dtype=int)
    V[0] = logits[0]
    for t in range(1, n):
        for s in range(T):
            prob = V[t - 1] + np.log(transition[:, s]) + logits[t, s]
            V[t, s] = np.max(prob)
            backpointer[t, s] = np.argmax(prob)
    best_path = [np.argmax(V[-1])]
    for t in range(n-1, 0, -1):
        best_path.append(backpointer[t, best_path[-1]])
    best_path.reverse()
    return [tags[s] for s in best_path]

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

def predict(model, sentence, word_to_index, char_to_index, tag_to_index, transition, device):
    words = [word for word, _ in sentence]
    word_indices = [word_to_index.get(word, word_to_index['<UNK>']) for word in words]
    char_indices = [[char_to_index.get(char, char_to_index['<UNK>']) for char in word] for word in words]    
    max_char_len = max(len(c) for c in char_indices)
    padded_char_indices = [c + [0] * (max_char_len - len(c)) for c in char_indices]
    word_indices = torch.tensor(word_indices).unsqueeze(0).to(device)
    char_indices = torch.tensor(padded_char_indices).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(word_indices, char_indices)
    logits = logits.squeeze(0).cpu().numpy()
    tags = list(tag_to_index.keys())
    predicted_tags = viterbi_decode(logits, transition, tags)
    return predicted_tags[:len(words)]

def predict_and_write_output(test_file, output_file, model, word_to_index, char_to_index, tag_to_index, transition, device):
    tags = list(tag_to_index.keys())
    test_sentences = read_data(test_file, tags)
    with open(output_file, 'w', encoding = 'utf-8') as f:
        for sentence in test_sentences:
            predicted_tags = predict(model, sentence, word_to_index, char_to_index, tag_to_index, transition, device)
            for (word, _), tag in zip(sentence, predicted_tags):
                f.write(f"{word} {tag}\n")
            f.write("\n")

def main(test_file, lang, output_file):
    with open(f"{lang}_transformer.pkl", 'rb') as f:
        checkpoint = pickle.load(f)
    word_to_index = checkpoint['word_to_index']
    char_to_index = checkpoint['char_to_index']
    tag_to_index = checkpoint['tag_to_index']
    transition_matrix = checkpoint['transition_matrix']
    model = TransformerNER(len(word_to_index), len(char_to_index), len(tag_to_index)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    predict_and_write_output(test_file, output_file, model, word_to_index, char_to_index, tag_to_index, transition_matrix, device)
    print(f"{lang}数据集的预测结果已写入 {output_file}")

test_file = input("请输入测试文件路径: ").strip()
lang = input("请输入语言 (English or Chinese): ").strip()
output_file = input("请输入输出文件路径: ").strip()
main(test_file, lang, output_file)