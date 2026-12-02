# LLM Fine-Tuning with Unsloth

This [notebook](./llm_fine_tuning_%285%29.ipynb) demonstrates supervised fine-tuning of **Meta Llama 3.1 8B Instruct** with Unsloth and Hugging Face TRL. It uses QLoRA to train LoRA adapters on a frozen 4-bit base model, reducing GPU memory use.

## Quick start

1. Upload the notebook to [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → GPU**. You can also use Jupyter on Linux with an NVIDIA CUDA GPU.
2. Run the cells in order, starting with `!pip install unsloth`. The notebook checks for CUDA and downloads the model and dataset from Hugging Face. If Colab prompts for a restart, continue from the import cells afterward. Dependencies are unpinned.
3. Run the final cell and copy `fine_tuned_model/` to persistent storage before the Colab session ends. It contains the LoRA adapters and tokenizer. You’ll need the base model to use the adapters. The trainer’s output directory is `outputs/`.

## Data and training

- **Dataset.** The notebook filters invalid entries from the `text` column of LAION OIG’s `unified_chip2.jsonl` and makes a 90/10 train/validation split (189,260 / 21,029 examples in the saved output). Custom datasets need a non-empty string `text` field per record. Training uses the original formatting and computes loss on both sides of each exchange. [LAION OIG](https://huggingface.co/datasets/laion/OIG)
- **Settings.** Sequence length up to 2,048 tokens, LoRA rank and alpha of 16, batch size of 2 per GPU with 4 gradient accumulation steps, learning rate of `2e-4`, and seed `3407`. [Base model](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct)
- **Run scope.** The notebook is configured for 60 optimizer steps, a fraction of one epoch. It evaluates the full validation split every 10 steps, which can take time. The saved training output ends during startup, before the adapter export cell.

[Unsloth documentation](https://docs.unsloth.ai/) · [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer)
