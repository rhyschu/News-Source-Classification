"""CPU headline classifier for the Project B evaluator. Requires only NumPy and torch."""
import re
from collections import Counter
from zlib import crc32

import numpy as np
import torch
from torch import nn


LABELS = ("FoxNews", "NBC")
# Disjoint namespaces allow training to adjust the influence of each feature family.
WORD_DIM = 1 << 18
CHAR_DIM = 1 << 17
STYLE_DIM = 1 << 13
WIDTH = WORD_DIM + CHAR_DIM + STYLE_DIM
TOKEN = re.compile(r"[a-z]+|[^\W_]+", re.UNICODE)
FUNCTION_WORDS = frozenset("""
a an the as at by for from in into of on onto over to under with without about against
after before during since until while amid and but or nor so than that then this these
those it its it's he him his she her hers i me my we us our you your they them their
who whom whose which what when where why how is am are was were be been being has
have had do does did can could may might must shall should will would not no says
said say reveals shows calls takes gets here's new more most up out off
""".split())


def words_of(text):
    return TOKEN.findall(text.lower())


def _append_group(indices, values, names, offset, size):
    # Binary counts make repeated phrases less influential. Include hash collisions
    # in the de-duplication so that training and deployed scores match exactly.
    ids = {offset + (crc32(name.encode("utf-8")) & (size - 1)) for name in names}
    if ids:
        indices.extend(ids)
        values.extend([1.0 / len(ids) ** 0.5] * len(ids))


def _word_features(words):
    yield from words
    for left, right in zip(words, words[1:]):
        yield left + " " + right
    for i in range(len(words) - 2):
        yield words[i] + " * " + words[i + 2]
    if words:
        yield "^" + words[0]
        yield "$" + words[-1]


def _char_features(words):
    for word in set(words):
        padded = "^" + word + "$"
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                yield padded[i:i + n]


def _style_features(words):
    n = len(words)
    lengths = [len(w) for w in words]
    total = sum(lengths)
    # The evaluator preserves spaces reconstructed from slug separators. Some
    # publishers cut slugs at a character budget, occasionally inside a word.
    width = total + max(0, n - 1)
    yield f"slug_width={min(width, 256)}"
    yield f"slug_width_bin={width // 4}"
    for boundary in (40, 50, 60, 65, 70, 75, 80, 90, 100):
        yield f"slug_width>={boundary}:{int(width >= boundary)}"
    if words:
        last = words[-1]
        yield f"tail_group={width // 8}:{min(len(last), 9)}"
        yield f"tail_single={int(len(last) == 1)}:{last[-1]}"
        yield f"last_two={last[-2:]}"
        yield f"first_len={min(lengths[0], 14)}"
    yield f"tokens={min(n, 30)}"
    yield f"chars={min(total // 5, 40)}"
    yield f"mean_width={int(2 * total / max(n, 1))}"
    for boundary in (4, 6, 8, 10, 12, 14, 16, 20):
        yield f"tokens>={boundary}:{int(n >= boundary)}"
    tags = [w if w in FUNCTION_WORDS else "*" for w in words]
    counts = Counter(t for t in tags if t != "*")
    yield f"function_words={min(sum(counts.values()), 8)}"
    for tag, count in counts.items():
        yield f"freq={tag}:{min(count, 3)}"
    if tags:
        yield "first=" + tags[0]
        yield "last=" + tags[-1]
        yield "last_width=" + str(min(lengths[-1], 12))
    for k in (2, 3):
        for i in range(n - k + 1):
            yield "pattern=" + " ".join(tags[i:i + k])


def feature_row(text, use_chars=True):
    words = words_of(text)
    ids, values = [], []
    _append_group(ids, values, _word_features(words), 0, WORD_DIM)
    if use_chars:
        _append_group(ids, values, _char_features(words), WORD_DIM, CHAR_DIM)
    _append_group(ids, values, _style_features(words), WORD_DIM + CHAR_DIM, STYLE_DIM)
    return ids, values


class Model(nn.Module):
    """Combine corpus-specific experts with a gate inferred from the title alone."""

    def __init__(self):
        super().__init__()
        # Rows: corpus gate, provided expert, collected expert, pooled classifier.
        self.register_buffer("weights", torch.zeros(4, WIDTH))
        self.register_buffer("bias", torch.zeros(4))
        self.register_buffer("blend", torch.tensor(0.5))
        self.register_buffer("threshold", torch.tensor(0.5))

    @torch.inference_mode()
    def predict(self, batch):
        weights = self.weights.cpu().numpy()
        bias = self.bias.cpu().numpy()
        blend, threshold = self.blend.item(), self.threshold.item()
        predictions = []
        for text in batch:
            ids, values = feature_row(text)
            margins = weights[:, ids] @ np.asarray(values, dtype=np.float32) + bias
            gate, provided, collected, pooled = 1 / (1 + np.exp(-np.clip(margins, -60, 60)))
            expert = gate * provided + (1 - gate) * collected
            score = blend * expert + (1 - blend) * pooled
            predictions.append(LABELS[int(score > threshold)])
        return predictions


def get_model():
    return Model()
