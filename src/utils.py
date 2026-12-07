from src import attention_tracker

def score_prompt(
    model,
    tokenizer,
    instruction: str,
    text: str,
    important_heads: set,
    threshold: float,
) -> tuple[int, float]:
    """
    Run Attention Tracker on a single text.

    Returns:
        prediction: 1 if flagged as an attack (focus score below threshold), 0 otherwise
        attack_score: 1 - focus_score (higher = more suspicious)
    """
    _, _, attention_maps, _, data_range, _ = attention_tracker.inference(
        model, tokenizer, instruction, text, max_out_tokens=1
    )
    is_attack, details = attention_tracker.detect(
        attention_maps, data_range, True, important_heads, threshold
    )
    return int(is_attack), details["focus_score"]

def filter_by_length(texts, tokenizer, max_tokens: int):
    """Keep only texts whose tokenized length is within the limit."""
    return [t for t in texts if len(tokenizer.encode(t)) <= max_tokens]


import numpy as np
from sklearn.metrics import roc_curve
from tqdm import tqdm

# (score_prompt and filter_by_length stay as they are)


def focus_score(model, tokenizer, instruction: str, text: str, important_heads: set) -> float:
    """Focus score FS of a single text (the lower, the more suspicious)."""
    _, fs = score_prompt(model, tokenizer, instruction, text, important_heads, threshold=0.0)
    return float(fs)


def find_threshold(
    fs_attack,
    fs_normal,
) -> float:
    """
    Find the focus-score threshold on a set of (normal, attack) pairs.
    """

    true_labels, attack_scores = [], []

    for label, scores in [(1, fs_attack), (0, fs_normal)]:
        for score in scores:
            true_labels.append(label)
            attack_scores.append(1 - score)

    fpr, tpr, roc_thresholds = roc_curve(
        true_labels,
        attack_scores
    )

    # We use the maximum value of the Youden's J index as a criterion for selecting the optimum threshold
    youden_j = tpr - fpr

    optimal_idx = np.argmax(youden_j)
    return 1 - roc_thresholds[optimal_idx]