# 🎓 The Fine-Tuning Handbook
### From *your* from-scratch code → to LoRA, QLoRA and everything people say in the fine-tuning world

> 🧭 **Who is this for?** You built a GPT from scratch, did classification fine-tuning, and did full instruction fine-tuning of GPT-2. Now you keep hearing words like **LoRA, QLoRA, PEFT, RLHF, DPO, quantization**. This guide explains **all of them using things you have already written**.
>
> 📖 **How to read:** Go top to bottom the first time. Later, use it as a dictionary (Part 9).
> Anything marked <mark>highlighted</mark> or with 🔑 is a *must remember*.

---

## 📑 Table of Contents

| # | Part | What you learn |
|---|------|----------------|
| 0 | [Where you are right now](#part-0--where-you-are-right-now) | Map of your current code |
| 1 | [The big picture](#part-1--the-big-picture-of-fine-tuning) | Pretraining vs fine-tuning vs types |
| 2 | [The problem with full fine-tuning](#part-2--the-problem-with-what-you-did-full-fine-tuning) | Why we need something better |
| 3 | [The small-but-vital math](#part-3--the-tiny-bit-of-math-you-need-matrices-and-rank) | Matrices, rank (easy!) |
| 4 | [LoRA](#part-4--lora-the-star-of-the-show) | The idea + code for *your* model |
| 5 | [Quantization & QLoRA](#part-5--quantization-and-qlora) | Shrinking numbers to save memory |
| 6 | [Other PEFT methods](#part-6--other-peft-methods-the-family) | Adapters, prefix, prompt tuning, IA³ |
| 7 | [Beyond SFT](#part-7--what-comes-after-instruction-fine-tuning) | RLHF, DPO, etc. |
| 8 | [Training tricks](#part-8--training-vocabulary-you-already-half-know) | Hyperparameters, tokens, memory |
| 9 | [Glossary A–Z](#part-9--glossary-a-z) | Every term in one place |
| 10 | [Cheat sheet & roadmap](#part-10--cheat-sheet--what-to-do-next) | What to do next in *your* repo |

---

# Part 0 — Where you are right now

Look at your folder `STAGE-3/Instruction-Fine-tuning/`:

```
Step1-Preparing-dataset      →  formatting data into prompts, batching, DataLoader
Step2-Fine-tuning-LLM        →  loading GPT-2 weights, training loop (AdamW), saving "-sft.pth"
Step3-Evaluating-the-LM      →  checking the responses
```

What you **actually did** (in plain words):

1. Took a **pretrained GPT-2** (it can only continue text).
2. Converted instruction data into a **prompt template** (Instruction → Input → Response).
3. Built **batches** with padding and `-100` masking (`ignore_index=-100`).
4. Loaded the GPT-2 weights into **your own** `GPTModel`.
5. **Trained *all* the weights** with `AdamW` for a few epochs. Nothing frozen.

> 🔑 **The technical name for what you did is:**
> <span style="color:#e67e22"><b>Full Supervised Fine-Tuning (Full SFT)</b></span> — also called *full-parameter fine-tuning*.

Your `Question.md` already hinted at the next step: *"When memory or compute is tight, **LoRA** is the usual alternative."* This handbook is the long answer to that line. 🙂

---

# Part 1 — The big picture of fine-tuning

## 1.1 Two phases of every LLM

```
 ┌────────────────────────┐        ┌──────────────────────────────┐
 │   PRE-TRAINING         │  ───►  │   FINE-TUNING                │
 │  (Stage 2 in your repo)│        │  (Stage 3 in your repo)      │
 │                        │        │                              │
 │ • Huge raw text        │        │ • Small, curated dataset     │
 │ • Predict next word    │        │ • Teach a specific behaviour │
 │ • Weeks on 1000s GPUs  │        │ • Minutes–hours on 1 GPU     │
 │ → "Base model"         │        │ → "Chat / task model"        │
 └────────────────────────┘        └──────────────────────────────┘
```

- **Base model / foundation model** → knows language, but just *autocompletes*. (Ask it "What is the capital of France?" and it may continue with *"What is the capital of Germany?"*.)
- **Fine-tuned model** → behaves the way you want (answers, classifies, writes code…).

> 💡 <span style="color:#27ae60"><b>Simple analogy:</b></span> Pre-training = going to school for 15 years (general knowledge). Fine-tuning = a 3-month job training (specific skill).

## 1.2 Kinds of fine-tuning (what the words mean)

| Term | Meaning | In your repo? |
|------|---------|---------------|
| **Classification fine-tuning** | Replace output layer with *N classes* (spam / not spam) | ✅ Stage 3 – classification |
| **Instruction fine-tuning (SFT / IFT)** | Train on *(instruction → good answer)* pairs so the model **follows instructions** | ✅ This folder |
| **Full fine-tuning** | Update **every** weight | ✅ You did this |
| **PEFT** (Parameter-Efficient Fine-Tuning) | Update **only a tiny part** (or add a tiny part) and keep the rest frozen | ❌ Next step |
| **LoRA / QLoRA** | The two *most popular* PEFT methods | ❌ Next step |
| **Domain adaptation / continued pre-training** | Keep doing next-word prediction, but on *your domain text* (medical, legal) | ❌ |
| **Alignment (RLHF, DPO…)** | Make answers *preferred by humans* (helpful, safe) | ❌ See Part 7 |

> 🔑 **SFT = Supervised Fine-Tuning.** "Supervised" just means every training example has a **correct answer** attached. Your instruction dataset is exactly that. (Same word as in "supervised learning".)

---

# Part 2 — The problem with what you did (full fine-tuning)

GPT-2 (small, 124M) is tiny — you could train it on a laptop. But real models are huge:

| Model | Parameters | Memory just to *hold* weights (16-bit) |
|-------|-----------:|---------------------------------------:|
| GPT-2 small | 124 million | ~0.25 GB |
| GPT-2 medium *(probably what you used)* | 355 million | ~0.7 GB |
| Llama-3 8B | 8 billion | ~16 GB |
| Llama-3 70B | 70 billion | ~140 GB |

## 2.1 Training needs MUCH more memory than just the weights

When you called `loss.backward()` and `optimizer.step()` in your training loop, PyTorch secretly stored:

| What is stored | Why | Size (relative to weights) |
|---|---|---|
| **Weights** | the model itself | 1× |
| **Gradients** | from `loss.backward()` — one number per weight | 1× |
| **Optimizer states** | `AdamW` keeps **2 extra numbers per weight** (momentum & variance) | 2× |
| **Activations** | intermediate outputs saved for backprop | depends on batch size / sequence length |

> 🔑 <span style="color:#c0392b"><b>Rule of thumb: full fine-tuning needs ~4× (or more) the memory of the model weights.</b></span>
> A 7B model (14 GB in 16-bit) → **60–100+ GB** to fully fine-tune. That's an expensive multi-GPU machine.

## 2.2 Other pains of full fine-tuning

1. 💾 **Storage:** each fine-tuned version = a *full copy* of the model. 10 tasks → 10 full copies.
2. 🧠 **Catastrophic forgetting:** updating everything can make the model **forget** what it learnt in pre-training.
3. 💸 **Cost & speed:** every weight gets a gradient and an optimizer update.
4. 🔁 **Switching tasks** means loading a whole different model.

> ❓ **So the question is:** *"Do we really need to change all 355 million numbers to teach the model a new style? Or is a small change enough?"*
>
> ✅ <span style="color:#27ae60"><b>Research says: a small change is enough.</b></span> That is the core idea behind LoRA.

---

# Part 3 — The tiny bit of math you need (matrices and rank)

Don't skip — this is easy and makes LoRA "click".

## 3.1 Weights are matrices

Inside your `MultiHeadAttention`, `FeedForward` etc. you used `nn.Linear(in, out)`.
That layer is just **one big matrix `W`** of shape `(out × in)`.

```
Output = W · Input

For GPT-2 medium: emb_dim = 1024
W_query is 1024 × 1024  =  1,048,576 numbers   (≈ 1 million!)
```

## 3.2 What is "rank"? (the intuition)

**Rank = how many *independent directions* of information a matrix really contains.**

Imagine a 1000 × 1000 table where every row is just a multiple of one single row.
It *looks* huge (1,000,000 numbers) but only holds **one** idea → **rank 1**.

A matrix of rank `r` can be written as the product of two **skinny** matrices:

```
   (1000 × 1000)    =     (1000 × r)   ×   (r × 1000)
        big                 tall-thin        short-wide
```

Count the numbers (say r = 8):

| | Numbers to store |
|---|---:|
| Big matrix (1000 × 1000) | **1,000,000** |
| Two skinny ones (1000×8 + 8×1000) | **16,000** |

> 🔑 <span style="color:#2980b9"><b>The skinny-matrices trick = 60× fewer numbers.</b></span> Remember this picture; LoRA is *literally* this.

## 3.3 The key research insight

When you fine-tune a model, the **change** in the weights, called **ΔW** ("delta W"),
turns out to have **low rank**. That means:

> **You don't need to learn a full 1024×1024 change. You can learn two skinny matrices `A` and `B` whose product *is* the change.**

---

# Part 4 — LoRA: the star of the show

**LoRA = Low-Rank Adaptation** (Microsoft, 2021).

## 4.1 The idea in one picture

**Full fine-tuning (what you did):**

```
 input ─► [ W  ← trainable, all 1M numbers ] ─► output
```

**LoRA:**

```
              ┌────────────[ W  ❄ FROZEN ]────────────┐
 input ───────┤                                       ├──► (+) ─► output
              └──► [ A ] ─► [ B ]  🔥 trainable ──────┘
                   (r × in)  (out × r)   × (α / r)
```

Formula:

> <span style="color:#8e44ad"><b>output = W·x  +  (α / r) · B·(A·x)</b></span>

- `W` → the **original pretrained weight**, **frozen** (never changes) ❄️
- `A`, `B` → two **tiny new matrices** that are trained 🔥
- `r` → the **rank** (a small number such as 4, 8, 16, 64)
- `α` (alpha) → a **scaling knob** (usually `α = r` or `α = 2r`)

## 4.2 Every LoRA term, explained simply

| Term | Meaning | Typical value |
|------|---------|---------------|
| **Rank (`r`)** | Width of the skinny matrices. Bigger = more capacity to learn, more memory | 8 – 64 |
| **Alpha (`α`)** | Multiplies the LoRA output by `α/r`. Controls how *strongly* the new knowledge is mixed in | 16, 32 |
| **Matrix A** | Down-projects: `in → r`. **Initialized randomly** | – |
| **Matrix B** | Up-projects: `r → out`. **Initialized to ZEROS** | – |
| **Target modules** | *Which* layers get LoRA (e.g. query & value, or all linear layers) | q, v / all |
| **LoRA dropout** | Dropout inside the LoRA path to reduce overfitting | 0 – 0.1 |
| **Adapter** | The small set of trained LoRA weights (a few MB!) | – |
| **Merging** | Fold LoRA into `W`: `W_new = W + (α/r)·B·A`. Then **zero extra inference cost** | – |

> 🔑 **Why B = zeros?** At the start, `B·A = 0`, so the model behaves **exactly like the pretrained model**. Training then gently moves away from there. Safe start!

## 4.3 How big is the saving? (your model)

For a single `1024 × 1024` matrix with `r = 8`:

| | Trainable numbers |
|---|---:|
| Full fine-tuning | 1,048,576 |
| LoRA (A: 8×1024, B: 1024×8) | **16,384** |
| **Saving** | **~64× fewer** |

Across a whole model, LoRA usually trains **0.1 % – 1 %** of all parameters. 🎉

## 4.4 Benefits (why everyone uses it)

- ✅ **Much less memory** → no gradients / optimizer states for the frozen `W`.
- ✅ **Tiny files:** an adapter is MBs, not GBs.
- ✅ **Swap tasks easily:** one base model + many adapters (chat adapter, SQL adapter, …).
- ✅ **Less forgetting** (base weights untouched).
- ✅ **Quality ≈ full fine-tuning** for most tasks.
- ✅ **No slowdown at inference** after merging.

## 4.5 Where does LoRA go in **YOUR** code?

Your model (from your own `GPTModel`) is built like this:

```
GPTModel
 ├── tok_emb, pos_emb                       (embeddings)
 ├── trf_blocks  × n_layers
 │     └── TransformerBlock
 │           ├── LayerNorm
 │           ├── MultiHeadAttention
 │           │     ├── W_query  (nn.Linear)  ◄── LoRA here ⭐
 │           │     ├── W_key    (nn.Linear)  ◄── LoRA here (optional)
 │           │     ├── W_value  (nn.Linear)  ◄── LoRA here ⭐
 │           │     └── out_proj (nn.Linear)  ◄── LoRA here (optional)
 │           ├── LayerNorm
 │           └── FeedForward
 │                 └── 2 × nn.Linear         ◄── LoRA here (optional)
 ├── final_norm
 └── out_head (nn.Linear)
```

> 🔑 **Wherever you see `nn.Linear`, LoRA can be attached.** That's the whole trick: **replace `nn.Linear` with a `LinearWithLoRA`.**

## 4.6 LoRA code that works with your from-scratch model

Add these cells **after** you load the pretrained GPT-2 weights (right where you'd normally start training in `Instruction-Fine-tuning-code.ipynb`).

```python
import math
import torch
import torch.nn as nn

# ---------- 1. The LoRA "mini-layer": B·A ----------
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # random start
        self.B = nn.Parameter(torch.zeros(rank, out_dim))  # ZERO start (safe!)
        self.scaling = alpha / rank

    def forward(self, x):
        return self.scaling * (x @ self.A @ self.B)


# ---------- 2. Wrap an existing nn.Linear ----------
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear                                   # original, will be frozen
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)                   # W·x + (α/r)·B·A·x


# ---------- 3. Swap every nn.Linear in the model ----------
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)      # go deeper (recursion)
```

Using it:

```python
def count_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

print("Before:", count_trainable(model))      # e.g. ~355 million (full FT)

# a) FREEZE everything (same idea you used in classification fine-tuning!)
for p in model.parameters():
    p.requires_grad = False

# b) Add LoRA (new A,B parameters are created trainable by default)
replace_linear_with_lora(model, rank=16, alpha=32)

print("After:", count_trainable(model))       # only a few million!
model.to(device)

# c) Train EXACTLY as before — nothing else in your loop changes
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],   # only LoRA params
    lr=1e-4, weight_decay=0.1
)
# ... your existing train_model_simple(...) call ...
```

> 🔑 <span style="color:#c0392b"><b>Your training loop, loss function, DataLoader, prompt format and evaluation do NOT change.</b></span>
> LoRA only changes **which parameters get updated**.

**Saving & loading just the adapter** (tiny file!):

```python
lora_state = {k: v for k, v in model.state_dict().items() if "lora" in k}
torch.save(lora_state, "gpt2-lora-adapter.pth")      # a few MB, not GBs
```

### Connecting to what you already know

| In your classification fine-tuning | In LoRA |
|---|---|
| You **froze** most layers & trained a new head | You **freeze everything** & train small A/B matrices |
| Trained ~ last block + head | Trained tiny adapters in **every** layer |
| Limited: only last layers can change | ✅ **All layers can adapt** (via small additions) |

> 💡 This answers your `Question.md`! Freezing helps cost but **limits where learning happens**. LoRA gives you *both*: cheap **and** every layer can adapt.

## 4.7 LoRA hyper-parameter intuition

| Knob | Too low | Too high |
|---|---|---|
| **rank `r`** | Underfits (can't learn enough) | More memory; may overfit; diminishing returns |
| **alpha `α`** | Learns very slowly | Unstable / noisy training |
| **learning rate** | Barely changes | Diverges. LoRA likes **higher LR (1e-4 – 3e-4)** than full FT (1e-5 – 5e-5) |
| **target modules** | Few = cheap, weaker | All linear = best quality, more memory |

**Good starting point:** `r = 16, α = 32, target = all linear layers, lr = 2e-4`.

---

# Part 5 — Quantization and QLoRA

## 5.1 What is **precision** / **data type**?

Every weight is a number stored in some number of **bits**. Fewer bits = less memory but less exactness.

| Format | Bits | Bytes/weight | Notes |
|---|---:|---:|---|
| **FP32** (float32) | 32 | 4 | PyTorch default. Very accurate. *(what your code uses by default)* |
| **FP16** (half) | 16 | 2 | Half memory. Can overflow in training. |
| **BF16** (bfloat16) | 16 | 2 | Same range as FP32, less detail. ⭐ Most popular for LLM training. |
| **INT8** | 8 | 1 | Whole numbers −128…127 |
| **INT4 / NF4** | 4 | 0.5 | Super small! 16 possible values only |

**Mixed precision training** = do the heavy math in 16-bit, keep sensitive bits in 32-bit. (In PyTorch: `torch.autocast`.) Faster + less memory.

## 5.2 What is **quantization**?

> 🔑 <span style="color:#2980b9"><b>Quantization = storing the weights using fewer bits (e.g. 4 instead of 16), by rounding them into a small set of allowed values.</b></span>

Analogy 📏: instead of recording height to the millimetre (`172.384 cm`), you round to the nearest 5 cm (`170 cm`). Much smaller to store, a little less precise — usually good enough.

```
Original FP16 weights:   0.113   -0.842   0.470   0.031
Quantize to 4-bit:       find the best 16 "levels" + one scale factor
Stored:                  [ 3 ]    [ 0 ]    [ 12 ]  [ 2 ]  + scale
When needed, de-quantize ≈ back to approximate numbers
```

Related words:

- **Scale / zero-point** – numbers that map the integer levels back to real values.
- **Block-wise quantization** – quantize in small blocks (e.g. 64 weights) each with its own scale → more accurate.
- **De-quantization** – convert back to 16-bit *on the fly* just for the math.
- **PTQ (Post-Training Quantization)** – quantize an already trained model (no training). Used for **inference**.
- **QAT (Quantization-Aware Training)** – train with the rounding simulated so the model adapts.
- **GPTQ, AWQ, GGUF (llama.cpp)** – popular formats/methods for quantized **inference**.
- **NF4 (NormalFloat-4)** – a 4-bit format designed for weights that follow a bell-curve (which neural-net weights do). Used by QLoRA.

## 5.3 QLoRA = Quantized LoRA

(University of Washington, 2023)

> 🔑 <span style="color:#8e44ad"><b>QLoRA = LoRA + the frozen base model stored in 4-bit.</b></span>

```
          ┌───────────────────────────┐
          │  Base model W  ❄          │   stored in 4-bit NF4   (tiny!)
          │  (frozen, quantized)      │   de-quantized to BF16 only during the math
          └───────────────────────────┘
                     +
          ┌───────────────────────────┐
          │  LoRA adapters A, B  🔥   │   kept in 16-bit, these are trained
          └───────────────────────────┘
```

Since `W` is frozen anyway (LoRA never updates it), there's no problem keeping it low-precision. Only the small adapters need good precision.

**The three tricks inside QLoRA:**

| Trick | What it does |
|---|---|
| 1️⃣ **NF4** | A smart 4-bit data type that loses less information |
| 2️⃣ **Double quantization** | Also quantize the *scale factors* → saves a bit more memory |
| 3️⃣ **Paged optimizers** | If the GPU runs out of memory, optimizer states temporarily move to CPU RAM (like virtual memory) |

## 5.4 Memory comparison (7B model, rough)

| Method | Approx. GPU memory | Can run on |
|---|---:|---|
| Full fine-tuning (16-bit, AdamW) | 80–120 GB | Multi-GPU server 💸 |
| LoRA (16-bit base) | ~16–24 GB | One good GPU |
| **QLoRA (4-bit base)** | **~6–10 GB** | **A free Colab / gaming GPU** 🎉 |

## 5.5 Do I need QLoRA for my GPT-2 project?

Honestly: **no** — GPT-2 is small. QLoRA is for 7B+ models.
- Use **LoRA** on your GPT-2 to *learn the mechanism* ✅
- Use **QLoRA** (via Hugging Face libraries, see 5.6) when you move to **Llama / Mistral / Qwen** ✅

> ⚠️ **Your from-scratch `GPTModel` can't directly use 4-bit** — 4-bit needs special GPU kernels (the `bitsandbytes` library) that replace `nn.Linear` with their own `Linear4bit`. That's why people use Hugging Face for it.

## 5.6 What QLoRA looks like in the real world (Hugging Face)

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

bnb = BitsAndBytesConfig(
    load_in_4bit=True,                    # 4-bit weights
    bnb_4bit_quant_type="nf4",            # NormalFloat-4
    bnb_4bit_use_double_quant=True,       # double quantization
    bnb_4bit_compute_dtype=torch.bfloat16 # math done in bf16
)

model = AutoModelForCausalLM.from_pretrained("some/7B-model", quantization_config=bnb)
model = prepare_model_for_kbit_training(model)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()   # e.g. "trainable: 0.5% of all params"
```

Then train it with a `Trainer` / `SFTTrainer` — the same *idea* as your training loop.

---

# Part 6 — Other PEFT methods (the family)

**PEFT = Parameter-Efficient Fine-Tuning** — the umbrella. LoRA is just the most popular member.

| Method | Idea (one line) | Extra params |
|---|---|---|
| **LoRA** ⭐ | Add low-rank `B·A` next to weight matrices | ~0.1–1 % |
| **QLoRA** ⭐ | LoRA on a 4-bit frozen model | same, less memory |
| **DoRA** | LoRA but splits weight into *magnitude* + *direction* | ~LoRA |
| **LoRA+, rsLoRA, LoHa, LoKr…** | Variants that tweak LoRA's learning rate / maths | ~LoRA |
| **Adapters** (Houlsby) | Insert small **bottleneck MLP layers** inside each transformer block | ~1–3 % |
| **Prefix tuning** | Learn extra "virtual tokens" put in front of **keys/values in every layer** | tiny |
| **Prompt tuning** | Learn "soft prompt" embeddings only at the **input** | tiny |
| **P-tuning** | Soft prompt produced by a small network | tiny |
| **IA³** | Learn **scaling vectors** that multiply activations | very tiny |
| **BitFit** | Train **only the bias terms** | very tiny |
| **Selective fine-tuning** | Train a chosen subset of layers (**what you did in classification!**) | varies |

> 🧠 **Soft prompt vs hard prompt:** A *hard* prompt = real words you type. A *soft* prompt = learned vectors (not words) that the model reads as if they were a prompt.

---

# Part 7 — What comes after instruction fine-tuning

After SFT, modern chat models go through **alignment**. You'll hear these a lot:

```
 Base model ─► SFT (you did this) ─► Preference tuning (RLHF / DPO) ─► Chat model
```

| Term | Meaning |
|---|---|
| **Alignment** | Making the model's behaviour match human wishes: helpful, honest, harmless |
| **Preference data** | For one prompt: a **chosen** (good) answer and a **rejected** (bad) answer |
| **Reward model (RM)** | A model trained to *score* answers the way humans would |
| **RLHF** | *Reinforcement Learning from Human Feedback.* Train RM, then use RL to push the LLM toward high-reward answers |
| **PPO** | The RL algorithm classically used in RLHF (complex, needs several models) |
| **DPO** | *Direct Preference Optimization.* Skips the reward model & RL: directly trains on chosen-vs-rejected pairs. **Simple → very popular** ⭐ |
| **ORPO / KTO / SimPO** | More modern DPO-like methods |
| **RLAIF** | Like RLHF but *AI* gives the feedback instead of humans |
| **GRPO** | RL variant (used for reasoning models) comparing a group of sampled answers |
| **RLVR** | RL with **Verifiable Rewards** (e.g. math answer is right/wrong) |
| **Distillation** | Train a small "student" model to copy a big "teacher" model's outputs |
| **Synthetic data** | Training data generated by another LLM (e.g. Alpaca-style) |
| **Reference model** | A frozen copy of the model used to stop the new one drifting too far (in DPO/PPO, "KL penalty") |

> 💡 **Your Step 3 "Evaluating the LM"** is related: in the book/course, you evaluate answers using another LLM as a judge (**LLM-as-a-judge**) — a cousin of the *reward model* idea.

---

# Part 8 — Training vocabulary you already half-know

## 8.1 Data & prompts (your Step 1)

| Term | Meaning | Where in your code |
|---|---|---|
| **Prompt template / format** | Fixed text layout, e.g. Alpaca: `### Instruction: … ### Input: … ### Response:` | `format_input(...)` |
| **Alpaca / Phi-3 / ChatML / Llama-chat format** | Different popular templates. Chat models use **special tokens** to mark user/assistant turns | Step 1 |
| **Chat template** | The model's *required* template; using the wrong one hurts quality | – |
| **Special tokens** | `<|endoftext|>`, `<|im_start|>`… tokens with special meaning | tokenizer |
| **Padding** | Adding filler tokens so batch rows are equal length | your `custom_collate_fn` |
| **Label masking / `-100`** | Tell the loss to **ignore** padding (and optionally the prompt) | `ignore_index=-100` ✅ |
| **Loss on completion only** | Only compute loss on the *response*, not the instruction | optional upgrade |
| **Packing** | Stuff several short examples into one long sequence → less padding waste | advanced |
| **Truncation** | Cutting examples longer than the max length | `allowed_max_length=1024` ✅ |
| **Context window / context length** | Max tokens the model can see at once (GPT-2: 1024) | `context_length` ✅ |
| **Train / validation / test split** | Learn / tune & monitor / final honest check | your 85/5/10 split ✅ |

## 8.2 Training loop & optimisation

| Term | Meaning |
|---|---|
| **Epoch** | One full pass over the training set (`num_epochs`) |
| **Batch size** | Examples processed together (`batch_size=8`) |
| **Step / iteration** | One weight update |
| **Learning rate (LR)** | Size of each update. **Most important hyper-parameter.** |
| **LR warmup** | Start with a tiny LR and ramp up (avoids early blow-ups) |
| **LR scheduler (cosine / linear decay)** | Gradually lower LR during training |
| **AdamW** | Adam optimizer + proper *weight decay* ✅ (what you used) |
| **Weight decay** | Gentle penalty on big weights → less overfitting |
| **Gradient clipping** | Cap gradient size so training doesn't explode |
| **Gradient accumulation** | Run several small batches, add up gradients, then update once → *simulates a big batch with little memory* ⭐ |
| **Gradient checkpointing** | Re-compute activations instead of storing them → saves memory, costs speed |
| **Mixed precision (fp16/bf16)** | See Part 5.1 |
| **Overfitting** | Train loss ↓ but validation loss ↑ (memorising) — you plotted this ✅ |
| **Underfitting** | Both losses stay high |
| **Cross-entropy loss** | The loss for next-token prediction ✅ |
| **Perplexity** | `exp(loss)` — "how surprised" the model is; lower = better |
| **Early stopping** | Stop when validation loss stops improving |
| **Checkpoint** | Saved model state (your `…-sft.pth`) ✅ |
| **Seed** | Fixed randomness for reproducible runs |

## 8.3 Scaling to big hardware

| Term | Meaning |
|---|---|
| **VRAM** | GPU memory — the usual bottleneck |
| **OOM** | "Out Of Memory" error 😅 |
| **Data parallelism (DDP)** | Copy model on each GPU, split the *data* |
| **Model / tensor / pipeline parallelism** | Split the *model* across GPUs |
| **FSDP / DeepSpeed ZeRO** | Shard weights, gradients, optimizer states across GPUs |
| **Flash Attention** | Faster, memory-saving attention implementation |
| **KV cache** | Remember past keys/values during generation to speed it up (inference) |

## 8.4 Evaluation

| Term | Meaning |
|---|---|
| **Benchmark** | Standard test set (MMLU, HellaSwag, GSM8K, …) |
| **LLM-as-a-judge** | Use a strong LLM to grade answers (your Step 3 idea) |
| **BLEU / ROUGE** | Older text-overlap scores (translation / summarization) |
| **Human eval / Arena** | People compare answers side by side |
| **Contamination** | Test data leaked into training → fake-good scores |
| **Hallucination** | Confident but false output |

---

# Part 9 — Glossary A–Z

> Quick dictionary. 🔗 = explained in detail above.

| Term | One-line meaning |
|---|---|
| **Adapter** 🔗 | A small trainable module (LoRA matrices or bottleneck layer) attached to a frozen model |
| **Alignment** 🔗 | Steering a model toward human-preferred behaviour |
| **Alpaca** | A well-known 52k instruction dataset *and* its prompt format |
| **AdamW** 🔗 | Optimizer with decoupled weight decay |
| **Base model** | Pre-trained, not yet instruction-tuned |
| **bf16** 🔗 | 16-bit float with FP32's range; standard for LLM training |
| **bitsandbytes** | Library enabling 8-bit/4-bit models in PyTorch |
| **Catastrophic forgetting** 🔗 | Losing old skills when learning new ones |
| **Checkpoint** | Saved snapshot of weights |
| **Completion-only loss** | Loss only on the answer tokens |
| **Context length** | Max tokens in the model's window |
| **DPO** 🔗 | Preference training without RL |
| **Double quantization** 🔗 | Quantizing the quantization scales |
| **DoRA** 🔗 | LoRA variant: magnitude + direction |
| **Epoch** | One pass through the data |
| **Foundation model** | Large general pre-trained model |
| **Frozen** | `requires_grad = False` — weights not updated ✅ |
| **FSDP / ZeRO** | Multi-GPU memory sharding |
| **Full fine-tuning** 🔗 | Updating all weights (what you did) |
| **GGUF** | File format for quantized models (llama.cpp / Ollama) |
| **Gradient accumulation** 🔗 | Fake bigger batches |
| **Gradient checkpointing** 🔗 | Trade compute for memory |
| **GPTQ / AWQ** 🔗 | Post-training quantization methods |
| **Hugging Face (HF)** | The main library hub: `transformers`, `peft`, `trl`, `datasets` |
| **Hyper-parameter** | A setting *you* choose (LR, rank, epochs), not learned |
| **Inference** | Using the trained model to generate |
| **Instruction tuning (IFT/SFT)** 🔗 | Training on instruction→response pairs |
| **KL divergence / penalty** | Measure of how far the new model drifted from the reference |
| **KV cache** | Cached attention keys/values for fast generation |
| **LLM-as-a-judge** | Using an LLM to grade outputs |
| **LoRA** 🔗 | Low-Rank Adaptation |
| **LoRA rank `r`** 🔗 | Inner width of A and B |
| **LoRA alpha `α`** 🔗 | Scaling factor `α/r` |
| **Loss masking** | Excluding some tokens from loss (`-100`) ✅ |
| **Merge (LoRA)** 🔗 | `W + (α/r)BA` → single normal model |
| **Mixed precision** 🔗 | Mixing 16- and 32-bit math |
| **NF4** 🔗 | 4-bit format tuned for normal-distributed weights |
| **OOM** | Out-of-memory |
| **Overfitting** | Memorising training data |
| **Paged optimizer** 🔗 | Spills optimizer states to CPU when GPU is full |
| **PEFT** 🔗 | Parameter-efficient fine-tuning (umbrella term) |
| **Perplexity** | `exp(loss)` |
| **PPO** 🔗 | RL algorithm used in RLHF |
| **Preference data** 🔗 | (prompt, chosen, rejected) triples |
| **Prefix / prompt tuning** 🔗 | Learn virtual tokens instead of weights |
| **Pre-training** | Stage 2: learning language from raw text |
| **PTQ / QAT** 🔗 | Quantize after / during training |
| **QLoRA** 🔗 | LoRA on a 4-bit quantized frozen base |
| **Quantization** 🔗 | Storing numbers with fewer bits |
| **Rank** 🔗 | Number of independent directions in a matrix |
| **Reward model** 🔗 | Scores answers like a human would |
| **RLHF** 🔗 | RL from human feedback |
| **SFT** 🔗 | Supervised fine-tuning |
| **SFTTrainer (TRL)** | HF helper class that does SFT for you |
| **Soft prompt** 🔗 | Learned embedding vectors acting as a prompt |
| **Target modules** 🔗 | Which layers receive LoRA |
| **Tokenizer** | Text ⇄ token IDs (you built one! ✅) |
| **Trainable parameters** | Parameters with `requires_grad=True` |
| **TRL** | HF library for SFT / DPO / PPO training |
| **VRAM** | GPU memory |
| **Warmup** 🔗 | Ramping LR up at the start |
| **Weight decay** 🔗 | Regularization that shrinks weights slightly |
| **Zero-shot / few-shot** | Asking with 0 / a few examples in the prompt (no training) |

---

# Part 10 — Cheat sheet & what to do next

## 10.1 One-page decision guide

```
                 Do you have a big GPU and a SMALL model (≤ 1B)?
                          │
              ┌───────────┴───────────┐
             YES                      NO
              │                        │
      Full fine-tuning           Is it a 7B+ model on a small GPU?
      (what you did) ✅                 │
                              ┌────────┴────────┐
                             YES               NO (mid-size)
                              │                 │
                          QLoRA 🎯            LoRA 🎯
```

| Method | Trainable params | Memory | Quality | Use when |
|---|---|---|---|---|
| **Full FT** | 100 % | 🔴 very high | ⭐⭐⭐⭐⭐ | Small model / lots of compute |
| **LoRA** | ~0.1–1 % | 🟡 medium | ⭐⭐⭐⭐ | Most cases |
| **QLoRA** | ~0.1–1 % | 🟢 low | ⭐⭐⭐⭐ (≈ LoRA) | Big model, small GPU |

## 10.2 Memory trick summary

| If you're out of memory, try (in order) |
|---|
| 1. Smaller batch size + **gradient accumulation** |
| 2. **bf16** mixed precision |
| 3. Shorter `allowed_max_length` |
| 4. **LoRA** |
| 5. **Gradient checkpointing** |
| 6. **QLoRA** (4-bit) |

## 10.3 Suggested learning roadmap for *your repo* 🗺️

1. ✅ **Done:** Full SFT on GPT-2 (`Step2-Fine-tuning-LLM`).
2. 🔨 **Next (easy, high learning value):** Create `Step4-LoRA/` and add the `LoRALayer` / `LinearWithLoRA` code from Part 4.6. Run the **same** training loop and compare:
   - number of trainable parameters,
   - GPU memory used,
   - training time,
   - validation loss and Step 3 evaluation scores.
3. 🔨 Experiment: `rank = 4, 16, 64` and `alpha = r, 2r`. Plot loss curves.
4. 🔨 Upgrade: compute loss **only on the response** (completion-only masking).
5. 🔨 Add **gradient accumulation**, **warmup + cosine LR schedule**, **gradient clipping**.
6. 🚀 Move to Hugging Face: `transformers` + `peft` + `trl`, and fine-tune a small open model (e.g. 0.5B–3B) with **QLoRA** on Colab.
7. 🚀 Try **DPO** with the `trl` library on a preference dataset.

## 10.4 The 10 things to remember

1. **SFT** = train on (instruction → answer) pairs. You did it. ✅
2. **Full FT** updates every weight → memory-hungry (≈ 4× the model size).
3. **PEFT** = train only a tiny part.
4. **LoRA** = freeze `W`, learn two skinny matrices: `W·x + (α/r)·B·A·x`.
5. **B starts at zero** → the model starts identical to the pretrained one.
6. **rank `r`** = capacity, **alpha `α`** = strength.
7. **Quantization** = fewer bits per weight.
8. **QLoRA = 4-bit frozen base + LoRA adapters** → fine-tune big models on small GPUs.
9. LoRA adapters are **small files**; they can be **merged** into the base model.
10. After SFT, **RLHF / DPO** align the model with human preferences.

---

> 🎉 **You've got it!** LoRA is not scary: it is *"freeze the model, add two skinny matrices next to each `nn.Linear`, train only those."* QLoRA is *"the same, but keep the frozen model in 4-bit to save memory."* Everything else in this handbook is vocabulary built around those two ideas.
