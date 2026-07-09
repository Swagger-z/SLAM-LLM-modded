import argparse
import json
import os
import re
import time
import logging
from functools import lru_cache
from tqdm import tqdm
import Levenshtein

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ------------------------------------------------
# NGRAM INDEX
# ------------------------------------------------

def build_ngram_index(names, n=2):
    """构建 N-gram 倒排索引"""
    index = {}

    for name in names:
        name = name.lower()

        if len(name) < n:
            continue

        for i in range(len(name) - n + 1):
            ngram = name[i:i+n]
            index.setdefault(ngram, set()).add(name)

    return index


def find_candidate_names(sentence, ngram_index, n=2):
    """从句子中找到候选热词"""

    candidates = set()

    sentence = sentence.lower()

    if len(sentence) < n:
        return candidates

    for i in range(len(sentence) - n + 1):

        ngram = sentence[i:i+n]

        if ngram in ngram_index:
            candidates.update(ngram_index[ngram])

    return candidates


# ------------------------------------------------
# SIMILARITY
# ------------------------------------------------

@lru_cache(maxsize=100000)
def similarity(a, b):
    return Levenshtein.ratio(a, b)


def generate_ngrams(sentence, n):

    words = sentence.split()

    if len(words) < n:
        return []

    return [
        " ".join(words[i:i+n])
        for i in range(len(words) - n + 1)
    ]


def calculate_similarity_score(name, sentence):

    name_words = name.split()

    n = len(name_words)

    ngrams = generate_ngrams(sentence, n)

    max_score = 0

    for ng in ngrams:

        score = similarity(name.lower(), ng.lower())

        if score > max_score:
            max_score = score

    return max_score


def score_candidates(candidates, sentence):

    scores = {}

    for c in candidates:

        score = calculate_similarity_score(c, sentence)

        scores[c] = score

    return scores


# ------------------------------------------------
# FILTER
# ------------------------------------------------

def filter_hotwords(
        sentence,
        biaswords,
        common_words,
        word_num=15,
        threshold=0.8,
        per_word_mode=False,
        first_n=1):

    if not sentence:
        return []

    # lower
    sentence = sentence.lower()

    # remove common words
    words = sentence.split()

    filtered_words = [
        w for w in words
        if w not in common_words
    ]

    filtered_sentence = " ".join(filtered_words)

    # ngram index
    ngram_index = build_ngram_index(biaswords)

    candidates = find_candidate_names(
        filtered_sentence,
        ngram_index
    )

    if not candidates:
        return []

    # ------------------------------------------------
    # MODE 1 sentence matching
    # ------------------------------------------------

    if not per_word_mode:

        scores = score_candidates(
            candidates,
            filtered_sentence
        )

        sorted_items = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        high_score = [
            (k, v)
            for k, v in sorted_items
            if v >= threshold
        ]

        if len(high_score) >= word_num:
            result = [k for k, _ in high_score]
        else:
            result = [k for k, _ in sorted_items[:word_num]]

    # ------------------------------------------------
    # MODE 2 per word matching
    # ------------------------------------------------

    else:

        result = []
        seen = set()

        for w in filtered_words:

            scores = {
                c: similarity(w, c)
                for c in candidates
            }

            sorted_items = sorted(
                scores.items(),
                key=lambda x: x[1],
                reverse=True
            )

            for k, _ in sorted_items[:first_n]:

                if k not in seen:
                    result.append(k)
                    seen.add(k)

    return result[:word_num]


# ------------------------------------------------
# IO
# ------------------------------------------------

def load_text_file(path):

    data = {}

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            parts = line.strip().split(maxsplit=1)

            if len(parts) != 2:
                continue

            data[parts[0]] = parts[1]

    logger.info(f"Loaded {len(data)} lines from {path}")

    return data


def load_list(path):

    items = []

    if not path:
        return items

    with open(path, "r", encoding="utf-8") as f:

        for line in f:
            w = line.strip()

            if w:
                items.append(w)

    logger.info(f"Loaded {len(items)} items from {path}")

    return items


# ------------------------------------------------
# MAIN
# ------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--hyp_path", required=True)
    parser.add_argument("--target_path", required=True)
    parser.add_argument("--biaswords_path", required=True)

    parser.add_argument("--common_words_path")

    parser.add_argument("--output_path", required=True)

    parser.add_argument("--word_num", type=int, default=15)

    parser.add_argument("--threshold", type=float, default=0.8)

    parser.add_argument("--per_word_mode", action="store_true")

    parser.add_argument("--first_n", type=int, default=1)

    args = parser.parse_args()

    start = time.time()

    hyps = load_text_file(args.hyp_path)

    targets = load_text_file(args.target_path)

    biaswords = load_list(args.biaswords_path)

    common_words = set(load_list(args.common_words_path))

    results = {}

    total_gt = 0
    total_found = 0

    for utt, sentence in tqdm(hyps.items()):

        target = targets.get(utt, "")

        pred_hotwords = filter_hotwords(
            sentence,
            biaswords,
            common_words,
            args.word_num,
            args.threshold,
            args.per_word_mode,
            args.first_n
        )

        gt_hotwords = [
            w for w in biaswords
            if w in target
        ]

        found = list(set(gt_hotwords) & set(pred_hotwords))

        total_gt += len(gt_hotwords)
        total_found += len(found)

        results[utt] = {
            "text": sentence,
            "target": target,
            "predicted_hotwords": pred_hotwords,
            "gt_hotwords": gt_hotwords,
            "found_hotwords": found
        }

    with open(args.output_path, "w", encoding="utf-8") as f:

        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False
        )

    recall = (total_found / total_gt) * 100 if total_gt > 0 else 0

    logger.info(f"Recall: {recall:.2f}%")

    logger.info(f"Finished in {time.time()-start:.2f}s")


if __name__ == "__main__":
    main()