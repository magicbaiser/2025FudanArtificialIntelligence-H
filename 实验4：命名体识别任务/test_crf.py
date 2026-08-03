import torch
import torch.nn as nn
import pickle
import os
from torch.utils.data import Dataset, DataLoader

ENGLISH_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
CHINESE_TAGS = [
    'O', 'B-NAME', 'M-NAME', 'E-NAME', 'S-NAME', 'B-CONT', 'M-CONT', 'E-CONT', 'S-CONT',
    'B-EDU', 'M-EDU', 'E-EDU', 'S-EDU', 'B-TITLE', 'M-TITLE', 'E-TITLE', 'S-TITLE',
    'B-ORG', 'M-ORG', 'E-ORG', 'S-ORG', 'B-RACE', 'M-RACE', 'E-RACE', 'S-RACE',
    'B-PRO', 'M-PRO', 'E-PRO', 'S-PRO', 'B-LOC', 'M-LOC', 'E-LOC', 'S-LOC'
]

UNIGRAM_TEMPLATES = [
    '%x[-3,0]', '%x[-2,0]', '%x[-1,0]', '%x[0,0]', '%x[1,0]', '%x[2,0]', '%x[3,0]',
    '%x[-2,0]/%x[-1,0]', '%x[-1,0]/%x[0,0]', '%x[-1,0]/%x[1,0]', '%x[0,0]/%x[1,0]', '%x[1,0]/%x[2,0]',
    '%x[0,0][:3]', '%x[0,0][-3:]',
    '%x[0,0].isupper'
]
BIGRAM_TEMPLATES = [
    '%x[-3,0]', '%x[-2,0]', '%x[-1,0]', '%x[0,0]', '%x[1,0]', '%x[2,0]', '%x[3,0]',
    '%x[-2,0]/%x[-1,0]', '%x[-1,0]/%x[0,0]', '%x[-1,0]/%x[1,0]', '%x[0,0]/%x[1,0]', '%x[1,0]/%x[2,0]',
    '%x[0,0][:3]', '%x[0,0][-3:]',
    '%x[0,0].isupper'
]

class CRF(nn.Module):
    def __init__(self, tags, feature_dict):
        super(CRF, self).__init__()
        self.tags = tags
        self.num_tags = len(tags)
        self.feature_dict = feature_dict
        self.weights = nn.Parameter(torch.empty(len(feature_dict), self.num_tags))
        self.transitions = nn.Parameter(torch.empty(self.num_tags, self.num_tags))
        nn.init.uniform_(self.weights, -0.001, 0.001)
        nn.init.uniform_(self.transitions, -0.001, 0.001)

    def forward_score(self, batch_sentences, batch_features):
        batch_size = len(batch_sentences)
        scores = torch.zeros(batch_size, device = self.weights.device)
        for b in range(batch_size):
            n = len(batch_sentences[b])
            prev_tag = None
            for i in range(n):
                feat_indices = batch_features[b][i]['feat_indices']
                prev_tag_indices = batch_features[b][i]['prev_tag_indices']
                curr_tag_idx = self.tags.index(batch_sentences[b][i][1] if isinstance(batch_sentences[b][i], tuple) else batch_sentences[b][i])
                mask = torch.ones_like(prev_tag_indices, dtype=torch.bool)
                if i > 0 and prev_tag is not None:
                    mask = (prev_tag_indices == self.tags.index(prev_tag)) | (prev_tag_indices == -1)
                    scores[b] = scores[b] + self.transitions[self.tags.index(prev_tag), curr_tag_idx]
                if mask.any():
                    scores[b] = scores[b] + self.weights[feat_indices[mask], curr_tag_idx].sum()
                prev_tag = batch_sentences[b][i][1] if isinstance(batch_sentences[b][i], tuple) else batch_sentences[b][i]
        return scores

def read_data(file_path, valid_tags):
    with open(file_path, 'r', encoding='utf-8') as f:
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

def extract_features(sentence, position, prev_tag = None, tags = None):
    features = []
    words = sentence if isinstance(sentence, list) else [word for word, _ in sentence]
    n = len(words)
    for temp in UNIGRAM_TEMPLATES:
        parts = temp.split('/')
        feat = ''
        for part in parts:
            if part == '%x[0,0].isupper':
                idx = position
                if 0 <= idx < n:
                    feat = str(words[idx][0].isupper())
                else:
                    feat = 'False'
                break
            elif part.endswith('[:3]') or part.endswith('[-3:]'):
                idx = position
                if 0 <= idx < n:
                    if part.endswith('[:3]'):
                        feat = words[idx][:3] if len(words[idx]) >= 3 else words[idx]
                    else:
                        feat = words[idx][-3:] if len(words[idx]) >= 3 else words[idx]
                else:
                    feat = '<BOS>' if idx < 0 else '<EOS>'
                break
            else:
                offset_str = part[2:-1]
                offset = int(offset_str.split(',')[0][1:])
                if offset_str.startswith('[-'):
                    offset = -offset
                idx = position + offset
                if 0 <= idx < n:
                    feat = feat + words[idx]
                else:
                    feat = feat +'<BOS>' if idx < 0 else '<EOS>'
                feat = feat + '/'
        if feat:
            feat = feat.rstrip('/')
            features.append((feat, tags.index(prev_tag) if prev_tag else -1))
    if prev_tag:
        for temp in BIGRAM_TEMPLATES:
            parts = temp.split('/')
            feat = ''
            for part in parts:
                if part == '%x[0,0].isupper':
                    idx = position
                    if 0 <= idx < n:
                        feat = str(words[idx][0].isupper())
                    else:
                        feat = 'False'
                    break
                elif part.endswith('[:3]') or part.endswith('[-3:]'):
                    idx = position
                    if 0 <= idx < n:
                        if part.endswith('[:3]'):
                            feat = words[idx][:3] if len(words[idx]) >= 3 else words[idx]
                        else:
                            feat = words[idx][-3:] if len(words[idx]) >= 3 else words[idx]
                    else:
                        feat = '<BOS>' if idx < 0 else '<EOS>'
                    break
                else:
                    offset_str = part[2:-1]
                    offset = int(offset_str.split(',')[0][1:])
                    if offset_str.startswith('[-'):
                        offset = -offset
                    idx = position + offset
                    if 0 <= idx < n:
                        feat = feat + words[idx]
                    else:
                        feat = feat + '<BOS>' if idx < 0 else '<EOS>'
                    feat = feat + '/'
            if feat:
                feat = feat.rstrip('/')
                features.append((feat, tags.index(prev_tag)))
    return features

class NERDataset(Dataset):
    def __init__(self, sentences, feature):
        self.sentences = sentences
        self.feature = feature

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx], self.feature[idx]

def load_model(model_path):
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['feature_dict']

def viterbi(batch_sentences, model, batch_features):
    batch_size = len(batch_sentences)
    max_len = max(len(sent) for sent in batch_sentences)
    T = model.num_tags
    device = model.weights.device
    V = torch.zeros(batch_size, max_len, T, device = device)
    backpointer = torch.zeros(batch_size, max_len, T, dtype = torch.long, device = device)
    mask = torch.ones(batch_size, max_len, device = device, dtype = torch.bool)
    for b in range(batch_size):
        mask[b, len(batch_sentences[b]):] = False
    feature_weights = torch.zeros(batch_size, max_len, T, device = device)
    for i in range(max_len):
        for b in range(batch_size):
            if i < len(batch_sentences[b]):
                feat_indices = batch_features[b][i]['feat_indices']
                prev_tag_indices = batch_features[b][i]['prev_tag_indices']
                valid_mask = (prev_tag_indices == -1) if i == 0 else (prev_tag_indices < T)
                if valid_mask.any():
                    feature_weights[b, i] = torch.sum(model.weights[feat_indices[valid_mask]], dim = 0)
    V[:, 0, :] = feature_weights[:, 0, :] * mask[:, 0].unsqueeze(1)
    for i in range(1, max_len):
        prev_scores = V[:, i-1].unsqueeze(2)
        curr_weights = feature_weights[:, i].unsqueeze(1)
        trans_scores = model.transitions.unsqueeze(0)
        scores = prev_scores + curr_weights + trans_scores
        V[:, i], backpointer[:, i] = torch.max(scores, dim=1)
        V[:, i] = V[:, i] * mask[:, i].unsqueeze(1)
    batch_paths = []
    for b in range(batch_size):
        n = len(batch_sentences[b])
        best_last = torch.argmax(V[b, n-1]).item()
        path = [best_last]
        for i in range(n-1, 0, -1):
            best_last = backpointer[b, i, best_last].item()
            path.append(best_last)
        path.reverse()
        batch_paths.append([model.tags[idx] for idx in path])
    return batch_paths

def predict_and_write_output(test_file, output_file, model, feature_dict, lang, batch_size = 32):
    tags = ENGLISH_TAGS if lang == "English" else CHINESE_TAGS
    test_sentences = read_data(test_file, tags)
    feature = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for sentence in test_sentences:
        words_only = [word for word, _ in sentence]
        sentence_features = []
        for i in range(len(words_only)):
            feats = extract_features(words_only, i, None, tags)
            feat_indices = []
            prev_tag_indices = []
            for feat, prev_tag_idx in feats:
                if feat in feature_dict:
                    feat_indices.append(feature_dict[feat])
                    prev_tag_indices.append(prev_tag_idx)
            sentence_features.append({
                'feat_indices': torch.tensor(feat_indices, dtype=torch.long).to(device),
                'prev_tag_indices': torch.tensor(prev_tag_indices, dtype=torch.long).to(device)
            })
        feature.append(sentence_features)
    dataset = NERDataset([[word for word, _ in sent] for sent in test_sentences], feature)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = False, collate_fn = lambda x: x)
    with open(output_file, 'w', encoding = 'utf-8') as f:
        for batch in dataloader:
            batch_sentences, batch_features = zip(*batch)
            predicted_tag_lists = viterbi(batch_sentences, model, batch_features)
            for sent, pred_tags in zip(batch_sentences, predicted_tag_lists):
                for word, tag in zip(sent, pred_tags):
                    f.write(f"{word} {tag}\n")
                f.write("\n")

test_file = input("请输入测试文件路径: ").strip()
lang = input("请输入语言 (English or Chinese): ").strip()
output_file = input("请输入输出文件路径: ").strip()
model_file = f"{lang}_crf.pkl"
model, feature_dict = load_model(model_file)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
predict_and_write_output(test_file, output_file, model, feature_dict, lang)
print(f"{lang} dataset predictions written to {output_file}")