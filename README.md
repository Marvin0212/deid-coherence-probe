# De-identification coherence probe

A small experiment: how much linguistic coherence do different
de-identification strategies destroy in German clinical letters?

This is a probe, not a paper. One script, one cheap proxy metric, one corpus.
The goal was a first signal, not a defensible result.

## Question

De-identification removes protected information from clinical text, and
different strategies intervene with different force: replacing entities with
placeholder tags, substituting fictive but realistic surrogates, or blunt
X-masking. Each changes the text. How much of its local coherence survives
each strategy?

## Method

Sentence-order discrimination as a coherence proxy:

1. For each corpus variant, split the letters into a training set (80%) and a
   held-out test set.
2. Train a Laplace-smoothed bigram language model on the training letters.
3. Slide a 4-sentence window over each test letter and compare the model's
   log-probability of the window in its original order against a random
   permutation of the same sentences.
4. Accuracy is the fraction of windows where the original order scores
   higher.

If the text is coherent and the model has captured any of that, original
order should outscore shuffled order. Accuracy near 0.5 means the model
finds no order signal. The proxy is cheap by design: no embeddings, no
fine-tuning, just counts. It measures only local, surface-level coherence.

## Usage

Point the script at a directory containing one subdirectory per corpus
variant, each holding plain-text letters (one file per letter):

```
corpus/
  orig/       # original letters
  entity/     # entities replaced with placeholder tags
  fictive/    # entities replaced with fictive surrogates
  X/          # entities masked with X characters
```

```
python3 coherence_probe.py --corpus-dir corpus
python3 coherence_probe.py --corpus-dir corpus --plot accuracy.png
```

Options: `--train-frac` (default 0.8), `--window` (sentences per comparison,
default 4), `--seed` (default 42). The script needs only the Python standard
library; `--plot` additionally requires matplotlib.

## What was observed

The original run of this experiment used letters from GraSCCo, a shareable
corpus of synthetic German clinical documents, plus three de-identified
variants of it. Discrimination accuracy per variant:

| variant | accuracy |
|---------|----------|
| orig    | 0.563    |
| entity  | 0.671    |
| fictive | 0.521    |
| X       | 0.550    |

Caveats first. These numbers come from the original implementation and
corpus files, which are not included in this repository (the provenance of
the previously committed corpus copies could not be verified, so they were
removed). The original script counted each window comparison twice in both
numerator and denominator, which leaves the ratio unchanged; this rewrite
counts each comparison once, so the accuracies are directly comparable. And
the signal is weak everywhere: 0.52 to 0.67 against a 0.50 chance baseline.

One curiosity: the entity-replaced variant scored highest, above the
original text. Repeated placeholder tags likely make bigram statistics more
predictable. A reminder that this metric rewards predictability, not
coherence as a human would judge it.

## Limitations

- A bigram model is a very weak reader; most of what makes a letter coherent
  is invisible to it.
- The signal is close to chance. With one corpus, one seed, and no
  confidence intervals, differences between variants should not be
  over-read.
- Single corpus, and a synthetic one. GraSCCo letters are constructed, not
  real clinical text.
- Results are not reproducible from this repository alone, since the corpus
  variants are not distributed with it.

## License

MIT
