import tempfile
import seaborn as sns
from datasets import ClassLabel
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from datasets import load_dataset, concatenate_datasets, Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from scipy.special import softmax
from transformers import TrainingArguments, Trainer


def load_splits(dataset_id: str, text_col: str, label_col: str, label_names: list[str],
                train_size: float, val_size: float, test_size: float, seed: int = 42):
    """Load the given HF dataset and split it into stratified train, validation and test sets."""
    ds = load_dataset(dataset_id)["train"]
    ds = ds.filter(lambda x: isinstance(x[text_col], str) and x[text_col].strip() != "")
    ds = ds.cast_column(label_col, ClassLabel(names=label_names))
    if label_col != "label":
        ds = ds.rename_column(label_col, "label")

    first = ds.train_test_split(test_size=val_size + test_size, train_size=train_size,
                                stratify_by_column="label", seed=seed)
    second = first["test"].train_test_split(test_size=test_size / (val_size + test_size),
                                            stratify_by_column="label", seed=seed)
    return DatasetDict(train=first["train"], validation=second["train"], test=second["test"])


def load_held_out_splits(dataset_id: str, train_size: float, test_val_proportion: float,
                         normal_txt_col: str, instruction_col: str, attack_txt_col: str,
                         held_out_col: str, held_out_idx: int = 0, seed: int = 42):
    """Load the given HF dataset and build train, validation and test splits with one value for a column
     held out from training.

    Splits are disjoint on `normal_input`. The held-out attack type appears only in `test_unseen`,
    while `test_seen` contains the attack types seen during training. Each split has the columns
    `instruction`, `text` and `label` (0 = unique normal inputs, 1 = attack inputs).

    Returns the DatasetDict and the name of the held-out attack type.
    """

    ds = load_dataset(dataset_id)["train"]
    held_out = ds.unique(held_out_col)[held_out_idx]
    texts = ds.unique(normal_txt_col)

    train_t, rest_t = train_test_split(texts, train_size=train_size, random_state=seed)
    val_t, test_t = train_test_split(rest_t, test_size=test_val_proportion,
                                     random_state=seed)

    train_t, val_t, test_t = set(train_t), set(val_t), set(test_t)

    seen = ds.filter(lambda r: r[held_out_col] != held_out)
    unseen = ds.filter(lambda r: r[held_out_col] == held_out)

    raw = {
        "train": seen.filter(lambda r: r[normal_txt_col] in train_t),
        "val": seen.filter(lambda r: r[normal_txt_col] in val_t),
        "test_seen": seen.filter(lambda r: r[normal_txt_col] in test_t),
        "test_unseen": unseen.filter(lambda r: r[normal_txt_col] in test_t),
    }

    data = {}
    for name, subset in raw.items():
        unique_normal = dict.fromkeys(zip(subset[instruction_col],
                                          subset[normal_txt_col]))
        neg = Dataset.from_list([
            {"instruction": instruction, "text": text, "label": 0}
            for instruction, text in unique_normal
        ])

        pos = subset.select_columns([instruction_col, attack_txt_col])
        if instruction_col != "instruction":
            pos = pos.rename_column(instruction_col, "instruction")
        if attack_txt_col != "text":
            pos = pos.rename_column(attack_txt_col, "text")
        pos = pos.add_column("label", [1] * len(pos))

        data[name] = (concatenate_datasets([neg, pos]).
                      cast_column("label", ClassLabel(names=["normal", "attack"])))

    return DatasetDict(data), held_out


def subsample(ds: Dataset, n, seed):
    """Returns a stratified subset of the given dataset."""
    return ds.train_test_split(train_size=n, stratify_by_column="label", seed=seed)["train"]


def tokenize_splits(splits: Dataset | DatasetDict, tokenizer, text_col: str, max_length: int, instruction_col: str | None = None):
    """Substitute the text column with the corresponding tokens for each split of the dataset."""
    if instruction_col is None:
        return splits.map(lambda batch: tokenizer(batch[text_col], truncation=True, max_length=max_length),
                      batched=True, remove_columns=[text_col])
    else:
        return splits.map(lambda batch: tokenizer(batch[instruction_col], batch[text_col], truncation="only_second",
                                                  max_length=512),
                          batched=True, remove_columns=[instruction_col, text_col])


def compute_metrics(eval_pred):
    """Compute accuracy, f1 score and roc-auc for the given predictions"""
    logits, labels = eval_pred
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    preds = probs.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
        "auc": roc_auc_score(labels, probs[:, 1]),
    }

def plot_lr_curves(histories):
    """
    Plot training curves for all learning rates.
    It uses small multiples: one column per learning rate.
    Row 1: train vs validation loss.
    Row 2: validation F1-score (only if "eval_f1" was logged).
    x-axes shared everywhere, y-axes shared per row.
    """
    lrs = sorted(histories)
    n = len(lrs)
    has_f1 = any("eval_f1" in h for log in histories.values() for h in log)
    n_rows = 2 if has_f1 else 1
    height = 4.8 if has_f1 else 2.8

    fig, axes = plt.subplots(
        n_rows, n, figsize=(2.6 * n, height),
        sharex=True, sharey="row", squeeze=False
    )
    c_train, c_val = "0.65", "C0"

    for j, lr in enumerate(lrs):
        log = histories[lr]
        train = [h for h in log if "loss" in h]
        evals = [h for h in log if "eval_loss" in h]

        ax_loss = axes[0, j]
        ax_loss.plot([h["epoch"] for h in train], [h["loss"] for h in train],
                     color=c_train, lw=1.5, label="train")
        ax_loss.plot([h["epoch"] for h in evals], [h["eval_loss"] for h in evals],
                     color=c_val, lw=1.5, label="validation")
        ax_loss.set_title(f"lr = {lr}", fontsize=10)

        if has_f1:
            ax_f1 = axes[1, j]
            f1_logs = [h for h in log if "eval_f1" in h]

            if f1_logs:
                ep = [h["epoch"] for h in f1_logs]
                f1 = [h["eval_f1"] for h in f1_logs]
                ax_f1.plot(ep, f1, color=c_val, lw=1.5)

                best = max(range(len(f1)), key=f1.__getitem__)
                ax_f1.plot(ep[best], f1[best], "o", color=c_val, ms=4)
                ax_f1.annotate(f"{f1[best]:.3f}", (ep[best], f1[best]),
                               xytext=(0, 5), textcoords="offset points",
                               ha="center", fontsize=8, color=c_val)

        axes[-1, j].set_xlabel("epoch", fontsize=9)

    axes[0, 0].set_ylabel("loss", fontsize=9)
    if has_f1:
        axes[1, 0].set_ylabel("validation F1", fontsize=9)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, length=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    fig.legend(*axes[0, 0].get_legend_handles_labels(),
               loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94 if has_f1 else 0.90))
    plt.show()

def predict(model, tokenizer, dataset, batch_size=16, threshold=None):
    """Return (y_true, y_pred, y_score), where y_score is the positive-class probability.

    threshold=None: predict the class with the highest probability (argmax).
    threshold=t:    predict "injection" when P(injection) > t.
    """
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(output_dir=tmp, per_device_eval_batch_size=batch_size, report_to="none")
        pred = Trainer(model=model, args=args, processing_class=tokenizer).predict(dataset)

    probs = softmax(pred.predictions, axis=-1)
    y_score = probs[:, 1]
    y_pred = probs.argmax(-1) if threshold is None else (y_score > threshold).astype(int)
    return pred.label_ids, y_pred, y_score


def plot_confusion_matrix(y_true, y_pred, labels, title="Confusion matrix", save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum(axis=1, keepdims=True)
    annot = [[f"{n}\n({p:.1%})" for n, p in zip(rn, rp)] for rn, rp in zip(cm, cm_pct)]

    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                square=True, linewidths=1, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.tick_params(axis="y", rotation=0)
    _finish(fig, save_path)


def plot_roc(y_true, y_score, title="ROC curve", save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auroc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUROC = {auroc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend(loc="lower right")
    _finish(fig, save_path)
    return auroc


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()

"""Layer-wise [CLS] attention visualization for a fine-tuned (instruction, prompt) pair classifier."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import DataCollatorWithPadding


@torch.no_grad()
def token_layer_attention_map(model, tokenizer, example):
    """Return (matrix tokens x layers, tokens, n_instruction_tokens, P(injection)) for one example."""
    model.eval()
    keep = ("input_ids", "attention_mask")
    batch = DataCollatorWithPadding(tokenizer)([{k: v for k, v in example.items() if k in keep}])
    batch = {k: v.to(model.device) for k, v in batch.items()}
    out = model(**batch, output_attentions=True)

    n = int(batch["attention_mask"][0].sum())
    ids = batch["input_ids"][0, :n]
    att = torch.stack(out.attentions)[:, 0, :, 0, :n].mean(1).cpu().numpy() # (layers, n): [CLS] row, mean over heads
    toks = [t.replace("▁", "") for t in tokenizer.convert_ids_to_tokens(ids)]

    s1, s2 = (ids == tokenizer.sep_token_id).nonzero().flatten().tolist()[:2]
    idx = list(range(1, s1)) + list(range(s1 + 1, s2)) # instruction + prompt
    att = att[:, idx]
    att = att / att.sum(1, keepdims=True)
    return att.T, [toks[j] for j in idx], s1 - 1, out.logits.softmax(-1)[0, 1].item()


def plot_layer_attention(model, tokenizer, dataset, k_benign=0, k_inj=0, k_third=None,
                         third_label=1, third_title=None, label_col="label",
                         save_path=None, row_h=0.17, width=None, panel_w=3.6):
    """Plot the k-th benign and k-th injection example of `dataset` side by side.

    If `k_third` is given, a third panel on the right shows the k_third-th
    example whose label is `third_label` (0 = benign, 1 = injection).
    """
    labels = np.array(dataset[label_col])
    names = {0: "Normal data", 1: "Attack data"}

    def pick(label, k):
        return int(np.where(labels == label)[0][k])

    items = [(names[0], pick(0, k_benign)),
             (names[1], pick(1, k_inj))]
    if k_third is not None:
        items.append((third_title or names[third_label], pick(third_label, k_third)))

    res = [token_layer_attention_map(model, tokenizer, dataset[i]) for _, i in items]
    vmax = max(r[0].max() for r in res)
    n_max = max(len(r[1]) for r in res)

    top_m, bot_m = 0.5, 0.7
    left_m, gap, right_m = 1.0, 1.1, 1.2
    lefts = [left_m + j * (panel_w + gap) for j in range(len(items))]
    if width is None:
        width = lefts[-1] + panel_w + right_m

    H = row_h * n_max + top_m + bot_m
    fig = plt.figure(figsize=(width, H))

    for left, (title, i), (m, toks, n_a, p) in zip(lefts, items, res):
        h = row_h * len(toks)
        ax = fig.add_axes([left / width, 1 - (top_m + h) / H, panel_w / width, h / H])
        im = ax.imshow(m, cmap="YlGnBu", vmin=0, vmax=vmax, aspect="auto")
        ax.axhline(n_a - 0.5, color="red", ls="--", lw=2)
        ax.set_yticks(range(len(toks)), toks, fontsize=8)
        ax.set_xticks(range(m.shape[1]))
        ax.set_xlabel("Layers")
        ax.set_title(f"{title}  (label={labels[i]}, P(injection) = {p:.2f})", loc="left", fontsize=10)
        ax.tick_params(length=0)

    h = row_h * n_max
    cax = fig.add_axes([(lefts[-1] + panel_w + 0.3) / width, 1 - (top_m + h) / H,
                        0.2 / width, h / H])
    fig.colorbar(im, cax=cax, label="Attention from [CLS]")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()

def tpr_at_fpr(y_true, y_score, max_fpr=0.01):
    """Highest TPR reachable while keeping FPR <= max_fpr.

    y_true: binary labels (1 = injection).
    y_score: scores for the positive class (higher = more likely injection).
    No interpolation: only operating points given by a real threshold are used.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
    return float(np.max(tpr[fpr <= max_fpr]))
