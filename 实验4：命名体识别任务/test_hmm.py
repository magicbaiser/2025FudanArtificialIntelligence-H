import pickle
import os
from collections import defaultdict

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

def viterbi(sentence, tags, initial_prob, transition_prob, emission_prob, words, tag_to_index, index_to_tag, lang):
    if not sentence:
        return []
    n = len(sentence)
    T = len(tags)
    V = [[0.0] * T for _ in range(n)]
    backpointer = [[0] * T for _ in range(n)]
    for s in range(T):
        tag = tags[s]
        word = sentence[0]
        is_capitalized = word[0].isupper() if word else False
        word_key = word if word in words else "UNK"
        emission = emission_prob[tag].get(word_key, emission_prob[tag]["UNK"])
        V[0][s] = initial_prob[tag] * emission
        backpointer[0][s] = 0
    for i in range(1, n):
        word = sentence[i]
        is_capitalized = word[0].isupper() if word else False
        word_key = word if word in words else "UNK"
        for s in range(T):
            tag = tags[s]
            max_prob = 0.0
            max_state = 0
            emission = emission_prob[tag].get(word_key, emission_prob[tag]["UNK"])
            if is_capitalized and tag != "O":
                emission = emission * 2.5
            for s_prev in range(T):
                tag_prev = tags[s_prev]
                if is_valid_transition(tag_prev, tag, tags, lang):
                    prob = V[i - 1][s_prev] * transition_prob[tag_prev][tag]
                    if prob > max_prob:
                        max_prob = prob
                        max_state = s_prev
            V[i][s] = max_prob * emission
            backpointer[i][s] = max_state
    best_last_state = max(range(T), key=lambda s: V[n - 1][s]) if n > 0 else 0
    path = [best_last_state]
    for i in range(n - 1, 0, -1):
        best_last_state = backpointer[i][best_last_state]
        path.append(best_last_state)
    path.reverse()
    return [index_to_tag[s] for s in path]

def load_model(model_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def predict_and_write_output(test_file, output_file, model, lang):
    test_sentences = read_data(test_file, model['tags'])
    tags = model['tags']
    words = model['words']
    initial_prob = model['initial_prob']
    transition_prob = model['transition_prob']
    emission_prob = model['emission_prob']
    tag_to_index = model['tag_to_index']
    index_to_tag = model['index_to_tag']
    with open(output_file, 'w', encoding = 'utf-8') as f:
        for sentence in test_sentences:
            words_only = [word for word, _ in sentence]
            if not words_only:
                continue
            predicted_tags = viterbi(words_only, tags, initial_prob, transition_prob, emission_prob, words, tag_to_index, index_to_tag, lang)
            for word, tag in zip(words_only, predicted_tags):
                f.write(f"{word} {tag}\n")
            f.write("\n")

test_file = input("请输入测试文件路径: ").strip()
lang = input("请输入语言 (English or Chinese): ").strip()
output_file = input("请输入输出文件路径: ").strip()
model_file = f"{lang}_hmm.pkl"
model = load_model(model_file)
predict_and_write_output(test_file, output_file, model, lang)
print(f"{lang} dataset predictions written to {output_file}")