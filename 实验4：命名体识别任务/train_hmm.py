import pickle
from collections import defaultdict
import os
import numpy as np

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

def is_valid_transition(tag_i, tag_j, tags, lang):
    if lang == "Chinese":
        if tag_j.startswith("M-"):
            entity = tag_j[2:]
            return tag_i == f"B-{entity}" or tag_i == f"M-{entity}"
        if tag_j.startswith("E-"):
            entity = tag_j[2:]
            return tag_i == f"B-{entity}" or tag_i == f"M-{entity}"
        if tag_j.startswith("S-") or tag_j == "O":
            return tag_i.startswith("E-") or tag_i.startswith("S-") or tag_i == "O"
        if tag_j.startswith("B-"):
            return tag_i.startswith("E-") or tag_i.startswith("S-") or tag_i == "O"
    elif lang == "English":
        if tag_j.startswith("I-"):
            entity = tag_j[2:]
            return tag_i == f"B-{entity}" or tag_i == f"I-{entity}"
    return True

def train_hmm(train_sentences, tags, lang):
    words = set()
    for sentence in train_sentences:
        for word, tag in sentence:
            if tag in tags:
                words.add(word)
    words = list(words)
    tag_to_index = {tag: i for i, tag in enumerate(tags)}
    index_to_tag = {i: tag for tag, i in tag_to_index.items()}
    tag_count = defaultdict(int)
    for sentence in train_sentences:
        for _, tag in sentence:
            if tag in tags:
                tag_count[tag] = tag_count[tag] + 1
    total_tags = sum(tag_count.values())
    initial_count = {tag: 0 for tag in tags}
    total_sentences = len(train_sentences)
    for sentence in train_sentences:
        if sentence:
            first_tag = sentence[0][1]
            if first_tag in tags:
                initial_count[first_tag] = initial_count[first_tag] + 1
    initial_prob = {}
    for tag in tags:
        initial_prob[tag] = (initial_count[tag] + 1) / (total_sentences + len(tags))
    transition_count = defaultdict(lambda: defaultdict(int))
    k_smoothing = 1
    for sentence in train_sentences:
        for i in range(len(sentence) - 1):
            tag_i = sentence[i][1]
            tag_j = sentence[i + 1][1]
            if tag_i in tags and tag_j in tags and is_valid_transition(tag_i, tag_j, tags, lang):
                transition_count[tag_i][tag_j] = transition_count[tag_i][tag_j] + 1
                tag_count[tag_i] = tag_count[tag_i] + 1
        last_tag = sentence[-1][1]
        if last_tag in tags:
            tag_count[last_tag] = tag_count[last_tag] + 1
    transition_prob = {}
    for tag_i in tags:
        transition_prob[tag_i] = {}
        total = sum(transition_count[tag_i].values()) + k_smoothing * len(tags)
        for tag_j in tags:
            if is_valid_transition(tag_i, tag_j, tags, lang):
                transition_prob[tag_i][tag_j] = (transition_count[tag_i][tag_j] + k_smoothing) / total
            else:
                transition_prob[tag_i][tag_j] = 1e-10
    emission_count = defaultdict(lambda: defaultdict(int))
    for sentence in train_sentences:
        for word, tag in sentence:
            if tag in tags:
                emission_count[tag][word] = emission_count[tag][word] + 1
    V = len(words) + 1
    emission_prob = {}
    for tag in tags:
        emission_prob[tag] = {}
        total = tag_count[tag] + V
        for word in words:
            emission_prob[tag][word] = (emission_count[tag][word] + 1) / total
        emission_prob[tag]["UNK"] = (tag_count[tag] / total_tags) / total
    return {
        'tags': tags,
        'words': words,
        'initial_prob': initial_prob,
        'transition_prob': transition_prob,
        'emission_prob': emission_prob,
        'tag_to_index': tag_to_index,
        'index_to_tag': index_to_tag
    }

def save_model(model, output_path):
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {output_path}")

def main(dataset_dir, lang):
    train_file = os.path.join(dataset_dir, "train.txt")
    output_file = f"{lang}_hmm.pkl"
    tags = ENGLISH_TAGS if lang == "English" else CHINESE_TAGS
    train_sentences = read_data(train_file, tags)
    model = train_hmm(train_sentences, tags, lang)
    save_model(model, output_file)

main("NER/English", lang = "English")    
main("NER/Chinese", lang = "Chinese")