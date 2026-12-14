import os
import time

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

MB = 1024 ** 2

def sync():
    """Ensures that all pending device operations have completed before
    execution continues. This is particularly important when measuring
    GPU inference latency.
    """
    torch.xpu.synchronize()


def encode(tokenizer, example, max_length=512):
    """Tokenize an instruction-text pair.

    Applies truncation to ensure that the encoded sequence does not
    exceed the specified maximum length.

    Args:
        tokenizer: Hugging Face tokenizer used to encode the input.
        example (dict): Input example containing "instruction" and "text".
        max_length (int, optional): Maximum number of tokens. Defaults to 512.

    Returns:
        BatchEncoding: Tokenized inputs as PyTorch tensors.
    """
    return tokenizer(
        example["instruction"],
        example["text"],
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )


def classify(model, tokenizer, example):
    """Run inference on a single example and return the predicted class.

    Tokenizes the input, transfers it to the specified device, and performs
    inference.

    Args:
        model: Trained classification model.
        tokenizer: Hugging Face tokenizer used to encode the input.
        example (dict): Input example containing "instruction" and "text".

    Returns:
        int: Predicted class index.
    """
    inputs = encode(tokenizer, example).to("xpu")
    with torch.inference_mode():
        return model(**inputs).logits.argmax(-1).item()


def token_lengths(tokenizer, data):
    """Compute the tokenized input length for each example.

    Args:
        tokenizer: Hugging Face tokenizer used to encode the inputs.
        data (iterable): Collection of examples containing "instruction"
            and "text" fields.

    Returns:
        numpy.ndarray: Array containing the number of tokens per example.
    """
    return np.array([
        encode(tokenizer, ex)["input_ids"].shape[1]
        for ex in data
    ])


def benchmark_latency(model, tokenizer, data, repeats=5):
    """Measure per-example inference latency over multiple repetitions.

    Performs an initial warm-up pass, followed by the requested number
    of passes, measuring the latency.

    Args:
        model: Trained classification model.
        tokenizer: Hugging Face tokenizer used to encode the inputs.
        data (iterable): Collection of examples to benchmark.
        repeats (int, optional): Number of timed repetitions.
            Defaults to 5.

    Returns:
        numpy.ndarray: Latency measurements in milliseconds, with shape
            (n_examples, repeats).
    """
    for ex in data:
        classify(model, tokenizer, ex)

    sync()

    times = np.zeros((len(data), repeats))
    for r in range(repeats):  # one full pass per repetition
        for i, ex in enumerate(data):
            start = time.perf_counter()
            classify(model, tokenizer, ex)
            sync()
            times[i, r] = (time.perf_counter() - start) * 1000

    return times


def weights_memory_mb(model):
    """Calculate the memory occupied by model parameters and buffers.

    Includes both trainable and non-trainable parameters, as well as
    registered model buffers.

    Args:
        model: PyTorch model whose memory footprint is measured.

    Returns:
        float: Total model memory in megabytes (MiB).
    """
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / MB


def benchmark_memory(model, tokenizer, data):
    """Measure memory usage in MB for each example:
    peak  - highest total allocation during the forward pass
    extra - peak minus what was already allocated (weights etc.)

    Before each measurement, synchronizes the device, clears unused
    cached memory, records the current allocated memory, and resets
    peak memory statistics.

    The peak includes model weights, input tensors, and intermediate
    allocations generated during the forward pass.

    Args:
        model: Trained classification model.
        tokenizer: Hugging Face tokenizer used to encode the inputs.
        data (iterable): Collection of examples to benchmark.

    Returns:
        tuple:
            - numpy.ndarray or None: Peak allocated memory per
              example, in megabytes (MiB).
            - numpy.ndarray or None: Additional peak memory allocated
              during inference relative to the baseline, in MiB.

        Returns (None, None) when running on CPU.
    """
    peak, extra = [], []

    for ex in data:
        sync()
        torch.xpu.empty_cache()
        base = torch.xpu.memory_allocated()
        torch.xpu.reset_peak_memory_stats()

        classify(model, tokenizer, ex)  # inputs are included in the peak
        sync()
        top = torch.xpu.max_memory_allocated()

        peak.append(top / MB)
        extra.append((top - base) / MB)

    return np.array(peak), np.array(extra)


def summarize(values, name, unit):
    """Print descriptive statistics for a collection of measurements.

    Reports the sample size, mean, standard deviation, median
    and maximum value.

    Args:
        values (array-like): Numerical measurements to summarize.
        name (str): Name of the measured quantity.
        unit (str): Measurement unit used in the output.

    Returns:
        None
    """
    print(f"{name} (n = {len(values)})")
    print(
        f"  mean {np.mean(values):.3f} {unit} "
        f"+- {np.std(values):.3f} {unit}"
    )
    print(
        f"  median {np.median(values):.3f} {unit} | "
        f"max {np.max(values):.3f} {unit}"
    )
    print(f"  min {np.min(values):.3f} {unit}")


def _finish(fig, save_path):
    """Finalize a Matplotlib figure and optionally save it to disk.

    Applies automatic layout adjustment, saves the figure when a path
    is provided, and displays it.

    Args:
        fig (matplotlib.figure.Figure): Figure to finalize.
        save_path (str or None): Destination path for the figure.
            If None, the figure is not saved.

    Returns:
        None
    """
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_distribution(values, xlabel, title, unit, bins=60, save_path=None):
    """Plot the distribution of measurements using a histogram and KDE.

    Displays vertical reference lines for the mean and median.

    Args:
        values (array-like): Numerical measurements to visualize.
        xlabel (str): Label for the x-axis.
        title (str): Figure title.
        unit (str): Measurement unit.
        bins (int, optional): Number of histogram bins. Defaults to 60.
        save_path (str or None, optional): Optional destination path
            for saving the figure. Defaults to None.

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    sns.histplot(
        values,
        bins=bins,
        stat="density",
        kde=True,
        color="C0",
        alpha=0.6,
        ax=ax
    )

    ax.axvline(
        np.mean(values),
        color="C3",
        ls="--",
        label=f"mean = {np.mean(values):.3f} {unit}"
    )

    ax.axvline(
        np.median(values),
        color="black",
        label=f"median = {np.median(values):.3f} {unit}"
    )

    ax.set(
        xlabel=xlabel,
        ylabel="probability density",
        title=title
    )

    sns.despine()
    ax.legend(frameon=False)

    _finish(fig, save_path)



def plot_vs_length(
    n_tokens,
    values,
    ylabel,
    title,
    unit,
    fit=True,
    save_path=None
):
    """Plot measurements against input token length.

    Optionally displays a linear regression line and its 95%
    confidence interval.

    Args:
        n_tokens (array-like): Number of tokens in each input example.
        values (array-like): Corresponding measured values.
        ylabel (str): Label for the y-axis.
        title (str): Figure title.
        unit (str): Measurement unit.
        fit (bool, optional): Whether to display a regression line
            and confidence interval. Defaults to True.
        save_path (str or None, optional): Optional figure output path.

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    sns.regplot(
        x=n_tokens,
        y=values,
        ci=95,
        fit_reg=fit,
        scatter_kws={"s": 18, "alpha": 0.7},
        line_kws={"color": "C3"},
        ax=ax
    )

    ax.set(
        xlabel="input length (tokens)",
        ylabel=ylabel,
        title=title
    )

    sns.despine()
    _finish(fig, save_path)