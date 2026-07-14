#!/usr/bin/env python3
"""Probe how much sentence-order coherence survives de-identification.

For each corpus variant (one subdirectory of --corpus-dir) the script:

1. splits the letters into a training set and a held-out test set,
2. trains a Laplace-smoothed bigram language model on the training letters,
3. slides a window of N sentences over each test letter and checks whether
   the model assigns a higher log-probability to the window in its original
   order than to a random permutation of the same sentences.

The fraction of windows where the original order wins is reported per
variant. 0.5 is chance; higher means the model still detects sentence
order, i.e. some local coherence survived the de-identification step.

Standard library only. matplotlib is required only for --plot.
"""

import argparse
import collections
import math
import random
import re
import sys
from pathlib import Path

Result = collections.namedtuple(
    "Result", "variant letters train test comparisons correct accuracy"
)


def split_sentences(text):
    """Naive sentence split on terminal punctuation followed by whitespace."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def train_bigram(texts):
    """Collect unigram and bigram counts over the given texts."""
    uni = collections.Counter()
    bi = collections.Counter()
    for text in texts:
        words = tokenize(text)
        uni.update(words)
        bi.update(zip(words, words[1:]))
    return uni, bi


def log_prob(words, uni, bi):
    """Laplace-smoothed (add-one) bigram log-probability of a token sequence."""
    vocab = len(uni) or 1
    total = 0.0
    for a, b in zip(words, words[1:]):
        total += math.log((bi[(a, b)] + 1) / (uni[a] + vocab))
    return total


def evaluate_variant(name, files, rng, train_frac, window):
    """Train on a split of the letters, discriminate order on the rest."""
    files = sorted(files)
    rng.shuffle(files)
    cut = int(train_frac * len(files))
    train_files, test_files = files[:cut], files[cut:]

    uni, bi = train_bigram(p.read_text(encoding="utf-8") for p in train_files)

    correct = comparisons = 0
    for path in test_files:
        sentences = split_sentences(path.read_text(encoding="utf-8"))
        if len(sentences) < window:
            continue
        for i in range(len(sentences) - window + 1):
            original = sentences[i : i + window]
            if len(set(original)) < 2:
                continue  # every permutation is identical, nothing to compare
            shuffled = original[:]
            while shuffled == original:
                rng.shuffle(shuffled)
            orig_words = tokenize(" ".join(original))
            shuf_words = tokenize(" ".join(shuffled))
            if not orig_words or not shuf_words:
                continue
            # One pairwise comparison, counted once.
            if log_prob(orig_words, uni, bi) > log_prob(shuf_words, uni, bi):
                correct += 1
            comparisons += 1

    accuracy = correct / comparisons if comparisons else float("nan")
    return Result(
        name, len(files), len(train_files), len(test_files),
        comparisons, correct, accuracy,
    )


def plot_results(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("--plot requires matplotlib (pip install matplotlib)")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([r.variant for r in results], [r.accuracy for r in results])
    ax.axhline(0.5, linestyle="--", linewidth=1, color="grey")
    ax.set_ylabel("ordered vs. shuffled accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Sentence-order discrimination by corpus variant")
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--corpus-dir", type=Path, required=True,
        help="directory with one subdirectory per corpus variant, each "
             "containing plain-text letters (one file per letter)",
    )
    parser.add_argument(
        "--train-frac", type=float, default=0.8,
        help="fraction of letters used to train the LM (default: 0.8)",
    )
    parser.add_argument(
        "--window", type=int, default=4,
        help="sentences per comparison window (default: 4)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for the split and the shuffles (default: 42)",
    )
    parser.add_argument(
        "--plot", nargs="?", const="coherence_accuracy.png", metavar="PNG",
        help="write a bar chart of the results (requires matplotlib); "
             "optional path, default: coherence_accuracy.png",
    )
    args = parser.parse_args(argv)

    if args.window < 2:
        parser.error("--window must be at least 2")
    if not 0 < args.train_frac < 1:
        parser.error("--train-frac must be strictly between 0 and 1")
    if not args.corpus_dir.is_dir():
        parser.error(f"not a directory: {args.corpus_dir}")

    variant_dirs = sorted(p for p in args.corpus_dir.iterdir() if p.is_dir())
    if not variant_dirs:
        parser.error(f"no variant subdirectories found in {args.corpus_dir}")

    results = []
    for vdir in variant_dirs:
        files = [
            p for p in vdir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        ]
        if not files:
            print(f"skipping {vdir.name}: no letters found", file=sys.stderr)
            continue
        # Fresh RNG per variant: identical letter counts get identical splits.
        rng = random.Random(args.seed)
        results.append(
            evaluate_variant(vdir.name, files, rng, args.train_frac, args.window)
        )

    if not results:
        sys.exit("no evaluable variants")

    header = (
        f"{'variant':<12} {'letters':>7} {'train':>5} {'test':>4} "
        f"{'comparisons':>11} {'accuracy':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        acc = f"{r.accuracy:.3f}" if r.comparisons else "n/a"
        print(
            f"{r.variant:<12} {r.letters:>7} {r.train:>5} {r.test:>4} "
            f"{r.comparisons:>11} {acc:>8}"
        )

    if args.plot:
        plot_results(results, args.plot)


if __name__ == "__main__":
    main()
