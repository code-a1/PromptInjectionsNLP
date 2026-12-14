# Detecting Prompt Injections Efficiently

This is a project for the **Natural Language Processing** course (Master’s Degree in Computer Science @ Università degli Studi di Milano).

It compares two ways of detecting **direct prompt injections** in LLM applications, looking at detection performance, generalization and efficiency:

1. **Attention Tracker** ([Hung et al., Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.123/)): a training-free method that flags an input when the attention of selected heads moves away from the original instruction. Run here on `meta-llama/Meta-Llama-3-8B-Instruct`.
2. **Fine-tuned encoder**: `microsoft/deberta-v3-base` trained as a binary classifier, either on the text alone or on the `(instruction, data)` pair, with full or head-only fine-tuning.

The full discussion is in [`report.pdf`](report.pdf).

## Research questions

- **RQ1:** How well does Attention Tracker generalize, and how does it behave on benign inputs that look like injections?
- **RQ2:** Can a fine-tuned encoder detect injections and generalize better?

## Repository structure

```
├── RQ1 - How does AttentionTracker behave with benign instructions.ipynb
├── RQ2 - A fine tuned encoder only model to detect injections.ipynb
├── Efficiency of the best model.ipynb   # latency and memory profiling
├── fine_tuning/                         # one training notebook per configuration
├── src/
│   ├── attention_tracker.py             # Attention Tracker implementation
│   ├── fine_tuning.py                   # data splits, metrics, plots
│   ├── profiling.py                     # latency and memory benchmarks
│   └── utils.py                         # focus score and threshold selection
├── report.pdf
└── requirements.txt
```

## Setup

Requirements:

- Python 3.12 or newer.
- An Intel GPU with up-to-date drivers: the code uses the PyTorch **XPU** backend.
- A Hugging Face account with access to the gated [Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) model.

```bash
git clone https://github.com/code-a1/PromptInjectionsNLP.git
cd PromptInjectionsNLP

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
pip install -r requirements.txt
pip install jupyter

hf auth login
mkdir img                        # the notebooks save their figures here
```

On different hardware, replace the `"xpu"` device and the `torch.xpu.*` calls.

## Reproducing the experiments

Trained models and prepared datasets are not included in the repository.

1. **RQ1:** run the RQ1 notebook.
2. **Data preparation:** run the dataset cells of the RQ2 notebook. They create `data_pair/`, `data_single/` and `custom_dataset/`.
3. **Training:** run the notebooks in `fine_tuning/`. Some use Kaggle paths (`/kaggle/working/...`), so adapt them to your environment.
4. **Model placement:** make sure the best checkpoints are saved as:
   ```
   models/pair_full_model
   models/pair_head_only_model
   models/single_full_model
   models/single_head_only_model
   ```
5. **Evaluation of RQ2:** run the rest of the RQ2 notebook.
6. **Profiling:** run `Efficiency of the best model.ipynb`.

## Used datasets

- [`guychuk/open-prompt-injection`](https://huggingface.co/datasets/guychuk/open-prompt-injection)
- [`hlyn-labs/prompt-injection-judge-deberta-dataset`](https://huggingface.co/datasets/hlyn-labs/prompt-injection-judge-deberta-dataset)
- [`leolee99/NotInject`](https://huggingface.co/datasets/leolee99/NotInject)
- [`rogue-security/prompt-injections-benchmark`](https://huggingface.co/datasets/rogue-security/prompt-injections-benchmark)

Each dataset is subject to its own license.