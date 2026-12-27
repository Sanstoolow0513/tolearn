# LLM: From Zero to Hero

[Zhuo (Wayland) Zhang](01%20-%20Background.md#About%20Me) · [English website](https://waylandzhang.github.io/en/introduction.html) · 22 February 2024

## Reading path

**Start here** · [Background](01%20-%20Background.md) → [What is LLM](02%20-%20What%20is%20LLM.md) → [How LLM Works](03%20-%20How%20LLM%20Works.md)  
**Build a model** · [Transformer Architecture](04%20-%20Transformer%20Architecture.md) → [Let's Code LLM](05%20-%20Let's%20Code%20LLM.md)  
**Further reading** · [Input Embedding](10%20-%20Input%20Embedding.md) → [Using RAG](25%20-%20Using%20RAG.md) → [Reference & Resources](26%20-%20Reference%20&%20Resources.md)

> [!abstract]- Transformer steps: explanation and Python code
>
> | Step | [Transformer Architecture](04%20-%20Transformer%20Architecture.md) | [Let's Code LLM](05%20-%20Let's%20Code%20LLM.md) |
> | --- | --- | --- |
> |  | [High Level Overview](04%20-%20Transformer%20Architecture.md#High%20Level%20Overview) | [Prepare the Environment](05%20-%20Let's%20Code%20LLM.md#Prepare%20the%20Environment) · [Setup Hyperparameters](05%20-%20Let's%20Code%20LLM.md#Setup%20Hyperparameters) · [Prepare the Dataset](05%20-%20Let's%20Code%20LLM.md#Prepare%20the%20Dataset) |
> | 1 | [Tokenization](04%20-%20Transformer%20Architecture.md#Step%201%20Tokenization) | [Tokenization](05%20-%20Let's%20Code%20LLM.md#Step%201%20Tokenization) |
> | 2 | [Word Embeddings](04%20-%20Transformer%20Architecture.md#Step%202%20Word%20Embeddings) | [Word Embedding](05%20-%20Let's%20Code%20LLM.md#Step%202%20Word%20Embedding) |
> | 3 | [Positional Encoding](04%20-%20Transformer%20Architecture.md#Step%203%20Positional%20Encoding) | [Positional Encoding](05%20-%20Let's%20Code%20LLM.md#Step%203%20Positional%20Encoding) · [Apply Positional Embedding](05%20-%20Let's%20Code%20LLM.md#Apply%20Positional%20Embedding) |
> | 4 | [Transformer Block](04%20-%20Transformer%20Architecture.md#Step%204%20Transformer%20Block) | [Transformer Block](05%20-%20Let's%20Code%20LLM.md#Step%204%20Transformer%20Block) |
> | 4.1 | [Multi-Head Attention Overview](04%20-%20Transformer%20Architecture.md#4.1%20Multi-Head%20Attention%20Overview) | [Multi-head Attention Overview](05%20-%20Let's%20Code%20LLM.md#4.1%20Multi-head%20Attention%20Overview) |
> | 4.2 | [Prepare Q,K,V](04%20-%20Transformer%20Architecture.md#4.2%20Prepare%20Q,K,V) | [Prepare Q,K,V](05%20-%20Let's%20Code%20LLM.md#4.2%20Prepare%20Q,K,V) |
> | 4.3 | [Calculate Q,K Attention](04%20-%20Transformer%20Architecture.md#4.3%20Calculate%20Q,K%20Attention) | [Calculate QK^T Attention](05%20-%20Let's%20Code%20LLM.md#4.3%20Calculate%20QK%5ET%20Attention) |
> | 4.4 | [Scale](04%20-%20Transformer%20Architecture.md#4.4%20Scale) | [Scale](05%20-%20Let's%20Code%20LLM.md#4.4%20Scale) |
> | 4.5 | [Mask](04%20-%20Transformer%20Architecture.md#4.5%20Mask) | [Mask](05%20-%20Let's%20Code%20LLM.md#4.5%20Mask) |
> | 4.6 | [Softmax](04%20-%20Transformer%20Architecture.md#4.6%20Softmax) | [Softmax](05%20-%20Let's%20Code%20LLM.md#4.6%20Softmax) |
> | 4.7 | [Calculate V Attention](04%20-%20Transformer%20Architecture.md#4.7%20Calculate%20V%20Attention) | [Calculate V Attention](05%20-%20Let's%20Code%20LLM.md#4.7%20Calculate%20V%20Attention) |
> | 4.8 | [Concatenate and Output](04%20-%20Transformer%20Architecture.md#4.8%20Concatenate%20and%20Output) | [Concatenate and Output](05%20-%20Let's%20Code%20LLM.md#4.8%20Concatenate%20and%20Output) |
> | 5 | [Residual Connection and Layer Normalization](04%20-%20Transformer%20Architecture.md#Step%205%20Residual%20Connection%20and%20Layer%20Normalization) | [Residual Connection and Layer Normalization](05%20-%20Let's%20Code%20LLM.md#Step%205%20Residual%20Connection%20and%20Layer%20Normalization) |
> | 6 | [Feed-Forward Network](04%20-%20Transformer%20Architecture.md#Step%206%20Feed-Forward%20Network) | [Feed Forward Network](05%20-%20Let's%20Code%20LLM.md#Step%206%20Feed%20Forward%20Network) |
> | 7 | [Repeat Step 4 to 6](04%20-%20Transformer%20Architecture.md#Step%207%20Repeat%20Step%204%20to%206) | [Repeat step 4 to 6](05%20-%20Let's%20Code%20LLM.md#Step%207%20Repeat%20step%204%20to%206) |
> | 8 | [Output Probabilities](04%20-%20Transformer%20Architecture.md#Step%208%20Output%20Probabilities) | [Output Probabilities](05%20-%20Let's%20Code%20LLM.md#Step%208%20Output%20Probabilities) |
> |  | [Conclusion](04%20-%20Transformer%20Architecture.md#Conclusion) | [Full Working Code](05%20-%20Let's%20Code%20LLM.md#Full%20Working%20Code) |

## Contents

The 18 entries in italics contain only “To be updated...” on the original site.

- [01 · Background](01%20-%20Background.md)
- [02 · What is LLM](02%20-%20What%20is%20LLM.md)
- [03 · How LLM Works](03%20-%20How%20LLM%20Works.md)
- [04 · Transformer Architecture](04%20-%20Transformer%20Architecture.md)
- [05 · Let's Code LLM](05%20-%20Let's%20Code%20LLM.md)
- *[06 · Let's Train LLM](06%20-%20Let's%20Train%20LLM.md)*
- *[07 · Let's Fine-tune LLM](07%20-%20Let's%20Fine-tune%20LLM.md)*
- *[08 · Advanced Topics](08%20-%20Advanced%20Topics.md)*
    - *[09 · Tokenization](09%20-%20Tokenization.md)*
    - [10 · Input Embedding](10%20-%20Input%20Embedding.md) — [Word Vector Embeddings](10%20-%20Input%20Embedding.md#Word%20Vector%20Embeddings)
    - *[11 · Positional Encoding](11%20-%20Positional%20Encoding.md)*
    - *[12 · What is Tensors](12%20-%20What%20is%20Tensors.md)*
    - *[13 · Dot Product](13%20-%20Dot%20Product.md)*
    - *[14 · Multi-Head Attention](14%20-%20Multi-Head%20Attention.md)*
    - *[15 · Layer Normalization](15%20-%20Layer%20Normalization.md)*
    - *[16 · Feed Forward](16%20-%20Feed%20Forward.md)*
    - *[17 · Dropout](17%20-%20Dropout.md)*
    - *[18 · Softmax](18%20-%20Softmax.md)*
    - *[19 · Gradient Descent](19%20-%20Gradient%20Descent.md)*
    - *[20 · Scaling Laws](20%20-%20Scaling%20Laws.md)*
- *[21 · General Techniques](21%20-%20General%20Techniques.md)*
    - *[22 · Using HuggingFace](22%20-%20Using%20HuggingFace.md)*
    - *[23 · Using OpenAI API](23%20-%20Using%20OpenAI%20API.md)*
    - *[24 · Using Langchain](24%20-%20Using%20Langchain.md)*
    - [25 · Using RAG](25%20-%20Using%20RAG.md) — two reading links
- [26 · Reference & Resources](26%20-%20Reference%20&%20Resources.md)

---

© Zhuo(Wayland) Zhang 2024 · [GitHub](https://github.com/waylandzhang) · [Twitter](https://x.com/waylandzhang) · [Medium](https://medium.com/@waylandzhang) · [YouTube](https://www.youtube.com/@waylandzhang) · [About Me](01%20-%20Background.md#About%20Me)
