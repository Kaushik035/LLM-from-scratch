# LLM From Scratch

A hands-on, notebook-based journey through building a GPT-style Large Language Model from the ground up — from raw text and tokenization, to pre-training, to fine-tuning for classification and instruction following.

**Author:** Kaushik Mandal — IIT Bombay '27

![stages to cover](image.png)

## Credits

This repo follows the excellent **"Build LLMs from scratch"** playlist by the [Vizuara](https://www.youtube.com/@vizuara) YouTube channel. All lecture content, structure and lesson numbering (`L02`, `L03`, ...) are based on that series — full credit to the Vizuara team.

Playlist: [Build LLMs from scratch (Vizuara)](https://youtube.com/playlist?list=PLPTV0NXA_ZSgsLAr8YCgCwhPIJNNtexWu)

## Disclaimer

- **Stage 1:** I did not watch every lecture. I already know the transformer architecture in depth, so I only watched the videos I felt I needed and spent little time on the GPT architecture. This is why some lesson numbers are missing from Stage 1.
- **Stage 2 and Stage 3:** I watched almost all of the videos.
- I am preparing for placements and went through most of the content quickly. If you spot any errors or mistakes in the notebooks or notes, please let me know by opening an issue or a pull request.

## The Three Stages

| Stage | Goal | Folder |
|-------|------|--------|
| **Stage 1** | Build the LLM architecture: data preparation, tokenization, embeddings, transformer components, GPT-2 model | [STAGE-1](STAGE-1/) |
| **Stage 2** | Pre-train the model: loss, training loop, decoding strategies, saving/loading weights | [STAGE-2](STAGE-2/) |
| **Stage 3** | Fine-tune the model: classification and instruction fine-tuning | [STAGE-3](STAGE-3/) |

Lessons are numbered (`L02`, `L03`, ...) in the order they should be studied.

---

## Stage 1 — Building the LLM Architecture

Understand what an LLM is and build every component needed for the model.

| Lesson | Topic |
|--------|-------|
| [L02-Basics](STAGE-1/L02-Basics/) | What LLMs are and the basics |
| [L03-Stages-of-Building-LLM](STAGE-1/L03-Stages-of-Building-LLM/) | Overview of the stages of building an LLM |
| [L04-Intro-to-Transformer](STAGE-1/L04-Intro-to-Transformer/) | Introduction to the transformer architecture |
| [L05-How-GPT3-Works](STAGE-1/L05-How-GPT3-Works/) | How GPT-3 works and its training idea |
| [L06-Stages-To-Build](STAGE-1/L06-Stages-To-Build/) | Roadmap of what we will build |
| [L07-Tokenization](STAGE-1/L07-Tokenization/) | Splitting text into tokens, building a tokenizer |
| [L08-GPT-Tokenizer-Byte-Pair-Encoding](STAGE-1/L08-GPT-Tokenizer-Byte-Pair-Encoding/) | Byte Pair Encoding (BPE), the GPT tokenizer |
| [L09-Creating_Input_target_pairs](STAGE-1/L09-Creating_Input_target_pairs/) | Sliding-window data loader for input/target pairs |
| [L10-Token-Embeddings](STAGE-1/L10-Token-Embeddings/) | Token (and positional) embeddings |
| [L20-LayerNormalization](STAGE-1/L20-LayerNormalization/) | Layer normalization |
| [L22-Shortcut-connections](STAGE-1/L22-Shortcut-connections/) | Shortcut (residual) connections |
| [L24-GPT2-124million](STAGE-1/L24-GPT2-124million/) | Assembling the 124M-parameter GPT-2 model |
| [L25-Predict-next-Token](STAGE-1/L25-Predict-next-Token/) | Generating text by predicting the next token |

## Stage 2 — Pre-training

Train the model on unlabeled text and learn to generate coherent output.

| Lesson | Topic |
|--------|-------|
| [L26-LLM-Loss-Function](STAGE-2/L26-LLM-Loss-Function.ipynb) | Cross-entropy loss, training/validation loss |
| [L28-LLM-Pre-Training](STAGE-2/L28-LLM-Pre-Training.ipynb) | The pre-training loop |
| [L29-Temperature-scaling](STAGE-2/L29-Temperature-scaling.ipynb) | Temperature scaling for controlling randomness |
| [L30-Top-k-sampling](STAGE-2/L30-Top-k-sampling.ipynb) | Top-k sampling for better text generation |
| [L31-Saving-&-Loading-model-weights](STAGE-2/L31-Saving-&-Loading-model-weights.ipynb) | Saving and loading model weights |
| [L32-Loading-pre-trained-weights](STAGE-2/L32-Loading-pre-trained-weights.ipynb) | Loading pre-trained OpenAI GPT-2 weights |

## Stage 3 — Fine-tuning

Adapt the pre-trained model to specific tasks. Each track is split into three steps: dataset preparation, model setup/fine-tuning, and evaluation.

### Classification Fine-tuning
[STAGE-3/Classification-Fine-tuning](STAGE-3/Classification-Fine-tuning/) — turn the LLM into a text classifier.

| Step | Topic |
|------|-------|
| [Step1-Dataset-Preparation](STAGE-3/Classification-Fine-tuning/Step1-Dataset-Preparation/) | Intro to fine-tuning, preparing the dataset and data loaders |
| [Step2-Model-Setup](STAGE-3/Classification-Fine-tuning/Step2-Model-Setup/) | Adapting the architecture with a classification head |
| [Step3-Model-Fine-tuning](STAGE-3/Classification-Fine-tuning/Step3-Model-Fine-tuning/) | Fine-tuning and evaluating the classifier |

### Instruction Fine-tuning
[STAGE-3/Instruction-Fine-tuning](STAGE-3/Instruction-Fine-tuning/) — teach the LLM to follow instructions.

| Step | Topic |
|------|-------|
| [Step1-Preparing-dataset](STAGE-3/Instruction-Fine-tuning/Step1-Preparing-dataset/) | Instruction dataset, prompt formatting, batching, data loaders |
| [Step2-Fine-tuning-LLM](STAGE-3/Instruction-Fine-tuning/Step2-Fine-tuning-LLM/) | Loading pre-trained weights and the training loop |
| [Step3-Evaluating-the-LM](STAGE-3/Instruction-Fine-tuning/Step3-Evaluating-the-LM/) | Evaluating the fine-tuned LLM |

Extra material: [Fine-tuning Glossary (LoRA, QLoRA, PEFT)](STAGE-3/Instruction-Fine-tuning/Fine-tuning-Glossary-LoRA-QLoRA.md).

---

## Repository Structure

```
LLM-from-scratch/
├── Assets/        # Sample data (e.g. the-verdict.txt)
├── STAGE-1/       # Building the LLM architecture
├── STAGE-2/       # Pre-training
├── STAGE-3/       # Fine-tuning (classification & instruction)
└── README.md
```

## How to Use This Repo

1. Clone the repo and open it in VS Code / Jupyter.
2. Install the usual dependencies: `torch`, `tiktoken`, `numpy`, `pandas`, `matplotlib`, `jupyter`.
3. Work through the lessons in order, running each notebook top to bottom.
