# Why We Freeze Weights in Classification FT but Not in Instruction FT

## Question
In classification fine-tuning we loaded the pretrained GPT-2 weights, froze them, and trained only the layers we needed. For instruction fine-tuning we loaded the same weights but did not freeze anything. Why?

## Short answer
It is a trade-off, not a fixed rule. The two tasks need different amounts of change from the model.

## Classification fine-tuning
- The model only reads the text and outputs a label (e.g. spam or not spam).
- GPT-2 already understands language, so its internal features are mostly good enough.
- The new part is the output layer, which is replaced: instead of one score per vocabulary token, it gives one score per class (e.g. 2).
- So we freeze most of the model and train only the new head, the last transformer block, and the final layer norm.
- Benefits: cheaper, faster, and avoids overwriting pretrained knowledge on a small dataset.

## Instruction fine-tuning
- The model must change how it behaves: understand the prompt template, follow instructions, and write answers in a particular style.
- That change is spread across the whole network (attention patterns and representations in every layer), not just the last block.
- Freezing most layers would leave too little room to learn this, and the responses would be worse.
- The output layer stays the same (it still predicts the next token over the vocabulary), so there is no new head to train in isolation.

## Analogy
- Classification: a skilled chef who only needs to learn a new order sheet. Keep the cooking skills, teach the labels.
- Instruction FT: retraining the chef to follow customers' requests in a new style, which means adjusting habits across the whole kitchen.

## Extra notes
- Freezing is not wrong for instruction tuning, just limiting.
- When memory or compute is tight, LoRA is the usual alternative: it trains small added matrices instead of all the weights.
- For classification, unfreezing everything often gives slightly better accuracy, but at a higher cost.