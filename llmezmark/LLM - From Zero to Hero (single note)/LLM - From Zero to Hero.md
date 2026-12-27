# LLM: From Zero to Hero

[Zhuo (Wayland) Zhang](#About%20Me) · [English website](https://waylandzhang.github.io/en/introduction.html) · 22 February 2024

## Reading path

**Start here** · [Background](#Background) → [What is LLM](#What%20is%20LLM) → [How LLM Works](#How%20LLM%20Works)  
**Build a model** · [Transformer Architecture](#Transformer%20Architecture) → [Let's Code LLM](#Let's%20Code%20LLM)  
**Further reading** · [Input Embedding](#Input%20Embedding) → [Using RAG](#Using%20RAG) → [Reference & Resources](#Reference%20&%20Resources)

> [!abstract]- Transformer steps: explanation and Python code
>
> | Step | [Transformer Architecture](#Transformer%20Architecture) | [Let's Code LLM](#Let's%20Code%20LLM) |
> | --- | --- | --- |
> |  | [High Level Overview](#Transformer%20Architecture#High%20Level%20Overview) | [Prepare the Environment](#Let's%20Code%20LLM#Prepare%20the%20Environment) · [Setup Hyperparameters](#Let's%20Code%20LLM#Setup%20Hyperparameters) · [Prepare the Dataset](#Let's%20Code%20LLM#Prepare%20the%20Dataset) |
> | 1 | [Tokenization](#Transformer%20Architecture#Step%201%20Tokenization) | [Tokenization](#Let's%20Code%20LLM#Step%201%20Tokenization) |
> | 2 | [Word Embeddings](#Transformer%20Architecture#Step%202%20Word%20Embeddings) | [Word Embedding](#Let's%20Code%20LLM#Step%202%20Word%20Embedding) |
> | 3 | [Positional Encoding](#Transformer%20Architecture#Step%203%20Positional%20Encoding) | [Positional Encoding](#Let's%20Code%20LLM#Step%203%20Positional%20Encoding) · [Apply Positional Embedding](#Let's%20Code%20LLM#Step%203%20Positional%20Encoding#Apply%20Positional%20Embedding) |
> | 4 | [Transformer Block](#Transformer%20Architecture#Step%204%20Transformer%20Block) | [Transformer Block](#Let's%20Code%20LLM#Step%204%20Transformer%20Block) |
> | 4.1 | [Multi-Head Attention Overview](#Transformer%20Architecture#4.1%20Multi-Head%20Attention%20Overview) | [Multi-head Attention Overview](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.1%20Multi-head%20Attention%20Overview) |
> | 4.2 | [Prepare Q,K,V](#Transformer%20Architecture#4.2%20Prepare%20Q,K,V) | [Prepare Q,K,V](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.2%20Prepare%20Q,K,V) |
> | 4.3 | [Calculate Q,K Attention](#Transformer%20Architecture#4.3%20Calculate%20Q,K%20Attention) | [Calculate QK^T Attention](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.3%20Calculate%20QK%5ET%20Attention) |
> | 4.4 | [Scale](#Transformer%20Architecture#4.4%20Scale) | [Scale](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.4%20Scale) |
> | 4.5 | [Mask](#Transformer%20Architecture#4.5%20Mask) | [Mask](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.5%20Mask) |
> | 4.6 | [Softmax](#Transformer%20Architecture#4.6%20Softmax) | [Softmax](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.6%20Softmax) |
> | 4.7 | [Calculate V Attention](#Transformer%20Architecture#4.7%20Calculate%20V%20Attention) | [Calculate V Attention](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.7%20Calculate%20V%20Attention) |
> | 4.8 | [Concatenate and Output](#Transformer%20Architecture#4.8%20Concatenate%20and%20Output) | [Concatenate and Output](#Let's%20Code%20LLM#Step%204%20Transformer%20Block#4.8%20Concatenate%20and%20Output) |
> | 5 | [Residual Connection and Layer Normalization](#Transformer%20Architecture#Step%205%20Residual%20Connection%20and%20Layer%20Normalization) | [Residual Connection and Layer Normalization](#Let's%20Code%20LLM#Step%205%20Residual%20Connection%20and%20Layer%20Normalization) |
> | 6 | [Feed-Forward Network](#Transformer%20Architecture#Step%206%20Feed-Forward%20Network) | [Feed Forward Network](#Let's%20Code%20LLM#Step%206%20Feed%20Forward%20Network) |
> | 7 | [Repeat Step 4 to 6](#Transformer%20Architecture#Step%207%20Repeat%20Step%204%20to%206) | [Repeat step 4 to 6](#Let's%20Code%20LLM#Step%207%20Repeat%20step%204%20to%206) |
> | 8 | [Output Probabilities](#Transformer%20Architecture#Step%208%20Output%20Probabilities) | [Output Probabilities](#Let's%20Code%20LLM#Step%208%20Output%20Probabilities) |
> |  | [Conclusion](#Transformer%20Architecture#Conclusion) | [Full Working Code](#Let's%20Code%20LLM#Full%20Working%20Code) |

## Contents

The 18 entries in italics contain only “To be updated...” on the original site.

- [01 · Background](#Background)
- [02 · What is LLM](#What%20is%20LLM)
- [03 · How LLM Works](#How%20LLM%20Works)
- [04 · Transformer Architecture](#Transformer%20Architecture)
- [05 · Let's Code LLM](#Let's%20Code%20LLM)
- *[06 · Let's Train LLM](#Let's%20Train%20LLM)*
- *[07 · Let's Fine-tune LLM](#Let's%20Fine-tune%20LLM)*
- *[08 · Advanced Topics](#Advanced%20Topics)*
    - *[09 · Tokenization](#Tokenization)*
    - [10 · Input Embedding](#Input%20Embedding) — [Word Vector Embeddings](#Word%20Vector%20Embeddings)
    - *[11 · Positional Encoding](#Positional%20Encoding)*
    - *[12 · What is Tensors](#What%20is%20Tensors)*
    - *[13 · Dot Product](#Dot%20Product)*
    - *[14 · Multi-Head Attention](#Multi-Head%20Attention)*
    - *[15 · Layer Normalization](#Layer%20Normalization)*
    - *[16 · Feed Forward](#Feed%20Forward)*
    - *[17 · Dropout](#Dropout)*
    - *[18 · Softmax](#Softmax)*
    - *[19 · Gradient Descent](#Gradient%20Descent)*
    - *[20 · Scaling Laws](#Scaling%20Laws)*
- *[21 · General Techniques](#General%20Techniques)*
    - *[22 · Using HuggingFace](#Using%20HuggingFace)*
    - *[23 · Using OpenAI API](#Using%20OpenAI%20API)*
    - *[24 · Using Langchain](#Using%20Langchain)*
    - [25 · Using RAG](#Using%20RAG) — two reading links
- [26 · Reference & Resources](#Reference%20&%20Resources)

---

© Zhuo(Wayland) Zhang 2024 · [GitHub](https://github.com/waylandzhang) · [Twitter](https://x.com/waylandzhang) · [Medium](https://medium.com/@waylandzhang) · [YouTube](https://www.youtube.com/@waylandzhang) · [About Me](#About%20Me)

---

## Background

Before 2023, I was a professional in the Cloud Computing domain, specializing in AWS, Azure, and GCP. I developed in-house infrastructure tools, including a Terraform replacement, and achieved the AWS Solution Architect Professional certification in 2019.

However, in 2023, I came across news of OpenAI's GPT model, which captivated me with its groundbreaking advancements in artificial intelligence. Eager to delve deeper into this fascinating field, I quickly became motivated to learn about the technology behind Large Language Models (LLMs).

**But like most of us, beginning with zero knowledge of LLM, it's hard to know where to start.**

After hundreds of hours of reading and experimenting, I've sorted out the best resources to help us get started. Assuming you only have a basic understanding of programming and middle school mathematics, this learning path will guide you through the fundamentals of AI and machine learning, and then help you to build your own Large Language Model.

### About Me

I'm a serial entrepreneur and a software engineer. I've been building software companies for over 15 years, in places like Beijing, Shanghai, Shenzhen, Silicon Valley, and Tokyo. I studied computer science at the University of Toronto during 2003 to 2007.

I am now a self-taught AI enthusiast. Throughout my learning journey, I discovered that mastering Large Language Models (LLMs) can be relatively straightforward. However, the challenge lies in the fact that while there are numerous excellent resources available, they are widely dispersed and the concepts are often unclear to beginners. Therefore, I decided to create this learning path to assist anyone who, like me, is eager to delve into the world of AI.

[Follow @waylandzhang](https://twitter.com/waylandzhang?ref_src=twsrc%5Etfw)

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/introduction.html) · [Contents](#Contents)

## What is LLM

### Model Definition

Large language models (LLMs) like ChatGPT are taking the tech world today. From [Wikipedia](https://en.wikipedia.org/wiki/Large_language_model), the definition of LLM is:

> [!tip]
> A large language model (LLM) is a language model notable for its ability to achieve general-purpose language understanding and generation. LLMs acquire these abilities by learning statistical relationships from text documents during a computationally intensive self-supervised and semi-supervised training process. LLMs are artificial neural networks following a transformer architecture.

in other words:

**LLMs are trained on vast datasets of texts like books, websites or user generated contents. They can generate new text that continues an initial prompt in a natural way.**

LLM model is basically a neural network with a lot of parameters. Roughly speaking, the more parameters, the better the model is. So we always hear about the size of the model, which is the number of parameters. For example, GPT-3 has 175 billion parameters, and GPT-4 may have over 1 trillion parameters.

**But what exactly a model looks like?**

### Model is just a file

A language model is just a binary file:

![A language model is just a file|400](images/a-language-model-is-just-a-file.png)

(from [Andrej Karpathy's build a GPT model from scratch)](https://www.youtube.com/watch?v=kCc8FmEb1nY))

In above image, the ***parameters*** file is *Meta's Llama-2-70b **model***, and its size is 140GB which contains 70b parameters (in a format of digits). The *run.c* file is the inference program, which is used to query the model.

Training these super large models are very expensive. It costs millions of dollars to train a model like GPT-3.

![Train on gpu concept|600](images/train-on-gpu-concept.png)

(from [Andrej Karpathy's build a GPT model from scratch)](https://www.youtube.com/watch?v=kCc8FmEb1nY))

As of today, the most outstanding model GPT-4 is no longer a single model, but a mixture of several models. Each model is trained or fine-tuned on a specific domain and work together to bring the best perform during inference.

But don't worry, our goal is to understand and learn about the fundamentals of large language models. Fortunately, we can still train a model (with much fewer parameters) on our personal computers. We will dive in and code it together, step-by-step, in the [Let's Code LLM](#Let's%20Code%20LLM) section soon.

### Model Inference

When the model is trained and ready, a user queries the model with a question, the question text is passed into that 140GB file and processed character-by-character then return the *most relevant* text as result outputs.

By meaning the **most relevant**, it means the model will return the text that are most likely to be the next character of the input text.

For example,

```text
> Input: "I like to eat"

> Output: "apple"

```

`apple` is returned as the next character, because "apple" is the most likely next character of "I like to eat" - based on the large datasets which the model was trained on.

Remember we mentioned books, websites above? Base on the chunk of data we provide, you can think of this way:

`I like to eat apple` is a very common sentence that the model *learned* for multiple times.

`I like to eat banana` is also a common sentence but less common than the one above.

So during training, the model:

> [!note]
> recorded `apple` with **0.375** probability to appear after `I like to eat`
>
> recorded `banana` with **0.146** probability to appear after `I like to eat`
>
> *... other character probabilities ...*

So these probabilities result in *probability sets* saved in the ***parameters*** model file. (*Probabilities* usually called *Weights* in machine learning field.)

*So basically, an LLM model is a probabilistic database that assigns a probability distribution to any given character and its relevant contextual characters.*

This sounds impossible before. But since the paper [《Attention is all you need》](https://arxiv.org/abs/2005.14165) was published in 2017, the **transformer architecture** was introduced to enable such contextual understanding possible by training a neural network on a very large dataset.

### Model Architecture

Before the advent of the LLM, machine training on neural networks was indeed limited to using relatively small datasets and had minimal capacity for contextual understanding. This means that early models were not able to understand text in the same way that humans do.

When the paper was first published, it was intended for training language-translation purpose models. However, the team at OpenAI discovered that the transformer architecture was the crucial solution for character prediction. Once trained on the entirety of internet data, the model could potentially comprehend the context of any text and coherently complete any sentence, much like a human.

Below is a diagram showing what happens inside the model training process:

![Llm diagram1|800](images/llm-diagram1.png)

Of-course we don't understand that at the first time we see it, but don't worry we will soon walk through it in the following topics.

Before we delve into the programmatic aspects and mathematical details, let's proceed to understand the concept and process of precisely how the model operates.

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/what-is-llm.html) · [Contents](#Contents)

## How LLM Works

1. A document ***completer*** model works like this:

```mermaid
flowchart LR
    head(("Prompt")) -->|send| torso(["Base Model"]) -->|send| tail(("Response"))
```

*user prompt:*

```text
A banana is
```

*model response:*

```text
an elongated, edible fruit
```

2. A document ***generator*** model works like this:

```mermaid
flowchart LR
    head(("Prompt")) -->|send| torso(["Fine-tuned & RLHF Model"]) -->|send| tail(("Response"))
```

*user prompt:*

```text
I want to buy a new car
```

*model response:*

```text
What kind of car do you want to buy?
```

Note the differences between the two above.

First model is just a document completer where it will only complete the prompt with what it finds with the highest possibility to become the next character. This is the model which we trained on the chunk of internet data, it's called the **base model**.

The second model is a document generator where it will generate a response *more like a human* based on the prompt question. This is the **ChatGPT model**.

The ChatGPT model is an inference model that can generate a response based on the prompt question. I'll say its 99% the base model, but with two extra steps of training: A **fine-tuning** step and a **reinforcement learning from human feedback** step.

### Pre-training: Base Model

This constitutes the very core of the AI revolution and is where the magic truly lies.

Training a model is a process of feeding it with a lot of data and let it learn from it.

As described in the [GPT-3 paper](https://arxiv.org/abs/2005.14165), the base model is trained on a large chunk of internet data. That's not an easy task for any individuals like you and me. It not only requires obtaining the data, but also requires a lot of computing power like GPU and TPU.

*But don't worry, we can still learn to train a small GPT model on our own computer. I'll show you how to do it in the next topic.*

The innovation behind LLM training lies in the introduction of the **Transformer architecture**, which enables the model to learn from vast quantities of data while preserving crucial *contextual relationships* between different parts of the input.

By maintaining these connections, the model can effectively infer new insights based on the provided contexts, whether they be individual words, sentences, paragraphs, or beyond. With this capability, LLM training has opened up new opportunities for natural language processing and generation tasks, allowing machines to better understand and respond to human communication.

The transformer architecture used to train the base model is shown below:

![Transformer paper architecture|400](images/transformer-paper-architecture.png)

This is a neural-network-based model training with some old and new techniques: `tokenization`, `embedding`, `position encoding`, `feed-forward`, `normalization`, `softmax`, `linear transformation`, and most importantly, `multi-head attention`.

This part is that you and me are all mostly interested in. We want to clearly understand the idea behind the architecture and how exactly the training was done. So from next topic and beyond, we will start dig into the paper, code and mathematics that used in training the base model.

### Fine-tuning: Train the Assistant

Fine-tuning is a very smart implementation. I guess it's first done by OpenAI. The idea is super simple but works intelligently: hire human labelers to create lots of Q&A conversation pairs (like 100k conversations). Then feed the model with the conversation pairs and let it learn from it.

This process is called ***Fine-tuning***. You know what happens after those 100k sample conversations are trained into the model? The model will start response like a human!

Let's take a look at those sample labeled conversations:

**Human labeled Q&A**

> Q: What is your name?
>
> A: My name is John.

**Human labeled Q&A**

> Q: What's the capital of China?
>
> A: China's capital is Beijing.

**Human labeled Q&A**

> Q: Summarize the plot of the movie Titanic.
>
> A: The movie Titanic is about a ship that sinks in the ocean.

Whoa, these sample Q&As are mocking the way we talk to each other.

By teaching the model these respond styles, the probability of the related contextual response will become very high and become response to a user's prompt. Through training the model in various conversational styles, we increase the likelihood that it will provide relevant and contextually appropriate responses to prompts.

This is how language models can appear so intelligent and human-like; by learning to mimic the rhythms and patterns of real-world conversations, they can convincingly simulate a back-and-forth dialogue with users.

At this step, we can say we obtained an ***Assistant Model***.

Below is a diagram of showing some highlights from pre-training the Base Model to the Fine-tuning the Assistant Model:

![Concept base fintune|600](images/concept-base-fintune.png)

(from [Andrej Karpathy's build a GPT model from scratch)](https://www.youtube.com/watch?v=kCc8FmEb1nY))

### RLHF: Reinforcement Learning from Human Feedback

On January 2022 OpenAI published their works on [Aligning language models to follow instructions](https://openai.com/research/instruction-following). In their blog post they describe how the model was futhur fine-tuned with human feedback:

![Introduct chat gpt|1652](images/introduct-chatGPT.png)

This one is a bit tricky. The idea is to let the model learn from human feedback. Instead of providing ~100k labeled Q&A pairs, they gather user's prompts and model responses, then let human rank them. Having the ranked conversations as the most-desired Q&A samples, then feed them to the model again and let it learn from it to improve its overall performance.

This process is introduced by OpenAI on its [blog](https://openai.com/research/instruction-following):

> [!tip]
> To make our models safer, more helpful, and more aligned, we use an existing technique called reinforcement learning from human feedback (RLHF). On prompts submitted by our customers to the API, our labelers provide demonstrations of the desired model behavior, and rank several outputs from our models. We then use this data to fine-tune GPT-3.

Here is a base model vs fine-tuned/RLHF response comparison:

| prompt: | ***Explain the moon landing to a 6 year old in a few sentences.*** |
| --- | --- |
| `Base` | *Explain the theory of gravity to a 6 year old.* |
|  | *Explain the theory of relativity to a 6 year old in a few sentences.* |
|  | *Explain the big bang theory to a 6 year old.* |
|  | *Explain evolution to a 6 year old.* |
| `Fine-tuned/RLHF` | *People went to the moon, and they took pictures of what they saw, and sent them back to the earth so we could all see them.* |

You can see without fine-tune and RLHF, the model is just a document completer.

### Prompt Engineering

Even with the fine-tuning and RLHF, the model still needs some help to get the desired response. And this is where the prompt engineering comes in.

In simple words, we can carefully design the prompt to get the desired response from the model (sometimes even without fine-tuning).

If you are not trying to dive too much into the mathematics and code, then **prompt engineering** is the good way to pay more attention, because it can get the best out of an LLM model simply by typing a better prompt.

Now let's look at an example:

*prompt:*

```text
The sky is
```

*output:*

```text
blue.
```

**Let's try to improve it a bit:**

*prompt:*

```text
Complete the sentence: 
The sky is
```

*output:*

```text
blue during the day and dark at night.
```

By including some instructions in the prompt, the model will know what to do and what to response.

**Let's look at another interesting example:**

*prompt:*

```text
When I was 6 my sister was half my age. Now
I’m 70 how old is my sister?
```

*output:*

```text
35
```

**The answer is wrong.** Correct answer should be 67. It looks like the model understands the questions but refers to a math calculation instead of logical inference.

Without fine-tuning and RLHF, we can get the correct answer solely by adding more example instructions to the prompt:

*prompt:*

```text
Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done,
there will be 21 trees. How many trees did the grove workers plant today?
A: We start with 15 trees. Later we have 21 trees. The difference must be the number of trees they planted.
So, they must have planted 21 - 15 = 6 trees. The answer is 6.
Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
A: There are 3 cars in the parking lot already. 2 more arrive. Now there are 3 + 2 = 5 cars. The answer is 5.
Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
A: Leah had 32 chocolates and Leah’s sister had 42. That means there were originally 32 + 42 = 74
chocolates. 35 have been eaten. So in total they still have 74 - 35 = 39 chocolates. The answer is 39.
Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops
did Jason give to Denny?
A: Jason had 20 lollipops. Since he only has 12 now, he must have given the rest to Denny. The number of
lollipops he has given to Denny must have been 20 - 12 = 8 lollipops. The answer is 8.
Q: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does
he have now?
A: He has 5 toys. He got 2 from mom, so after that he has 5 + 2 = 7 toys. Then he got 2 more from dad, so
in total he has 7 + 2 = 9 toys. The answer is 9.
Q: There were nine computers in the server room. Five more computers were installed each day, from
monday to thursday. How many computers are now in the server room?
A: There are 4 days from monday to thursday. 5 computers were added each day. That means in total 4 * 5 =
20 computers were added. There were 9 computers in the beginning, so now there are 9 + 20 = 29 computers.
The answer is 29.
Q: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many
golf balls did he have at the end of wednesday?
A: Michael initially had 58 balls. He lost 23 on Tuesday, so after that he has 58 - 23 = 35 balls. On
Wednesday he lost 2 more so now he has 35 - 2 = 33 balls. The answer is 33.
Q: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?
A: She bought 5 bagels for $3 each. This means she spent $15. She has $8 left.
Q: When I was 6 my sister was half my age. Now I’m 70 how old is my sister?
A:
```

*output:*

```text
When I was 6 my sister was half my age, so she was 3. Now I am 70, so she is 70 - 3 = 67. The answer is 67.
```

*output 2:*

```text
When the narrator was 6, his sister was half his age, which is 3. Now that the narrator is 70, his sister would be 70 - 3 = 67 years old. The answer is 67.
```

**Both answers are correct!** We simply add some examples as logic explanations to the prompt, then ask same question again. The model now can understand the question and answer it correctly.

*The above example was introduced by [Wang et al. (2022)](https://www.promptingguide.ai/techniques/consistency#:~:text=Wang%20et%20al,a%20new%20tab)) that computing for the final answer involves a few steps.*

Strong prompts can be used to guide the model to perform complex tasks, such as solving math problems or summarizing text. So `prompt engineering` also plays a very important role of the LLM ecosystem.

For more about prompt engineering, here is a good [prompting guide](https://www.promptingguide.ai/introduction/basics) tutorial.

### Summary

You have been reading down here, I'm sure it took a while to digest all the information, especially for those who are new to the LLM world. You're really ready to become an AI expert!

Now I believe we have covered sufficient ground in terms of basic concepts and background information. It is time for us to begin preparations to construct our very own Large Language Model. Enough with the theory, let's get hands-on as we move forward to the crucial component of the **Transformers architecture**.

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/how-llm-works.html) · [Contents](#Contents)

## Transformer Architecture

When I was new to AI and first encountered the Transformer Architecture, I felt overwhelmed by the sheer number of concepts and tutorials available to understand it. I noticed that some videos or articles assumed prior knowledge of natural language processing (NLP) concepts, while others were too lengthy and difficult to comprehend. To grasp the Transformer Architecture, I had to read numerous articles and watch several videos, and there were times when I got stuck due to a lack of basic knowledge that prevented me from fully understanding the topic, including:

```text
- Why input embedding can represent a word?
- What is a matrix multiplication and how the shape performs?
- what does softmax do?
- when the model is trained, where is it stored?
...
```

With all the complexities involved, I have found it challenging to completely master this architecture. Therefore, I urge you to be patient and make sure to watch the video clips first, as the concepts are relatively easy to understand once explained. If we proceed step-by-step, starting from the basics and gradually moving towards more advanced topics, I am confident that you will soon be on the same page as me.

If you are new to LLM, be sure to check out my previous articles introducing the LLMs, which explains the [basics of LLM](#What%20is%20LLM) and [how it works](#How%20LLM%20Works).

### High Level Overview

The **Transformer** model was first introduced in the paper [《Attention is all you need》](https://arxiv.org/abs/2005.14165) in 2017. The transformer architecture was intended for training language-translation purpose models. However, the team at OpenAI discovered that the transformer architecture was the crucial solution for character prediction. Once trained on the entirety of internet data, the model could potentially comprehend the context of any text and coherently complete any sentence, much like a human.

The model consists of two parts: the encoder and the decoder. In general, encoder-only architectures are proficient in extracting information from text for tasks like classification and regression, whereas decoder-only models specialize in generating text. For instance, GPT, which focuses on text generation, falls under the category of decoder-only models.

> [!note]
> **However, GPT models only use the decoder part of the transformer architecture.**

Let’s run through the key ideas of the architecture when training a model.

I drew a diagram to illustrate the training process of the GPT-like decoder-only transformer architecture:

![Decoder only transformer|500](images/decoder-only-transformer.jpg)

1. First, we require a sequence of input characters as training data. These inputs are converted into a vector embedding format.
2. Next, we add a positional encoding to the vector embeddings to capture each character's position within the sequence.
3. Subsequently, the model processes these input embeddings via a series of computational operations, ultimately generating a probability distribution over possible next characters for the given input text.
4. The model assesses the predicted outcome against the actual subsequent character from the training dataset, adjusting the probabilities or "weights" accordingly.
5. Finally, the model iteratively refines this process, updating its parameters continually to enhance the precision of future predictions.

Let's break into the details of each step.

### Step 1 : Tokenization

Tokenization is the first step of a transformer model that:

***Translates an input sentence into a format of number representations.***

Tokenization is the process of dividing text into smaller units called tokens, which can be words, sub-words, phrases, or characters. Because breaking phrases into smaller pieces helps the model to identify the underlying structure of the text and process it more efficiently.

For example:

```text
Chapter 1: Building Rapport and Capturing
```

The above sentence can be cut into:

`Chapter`, ` `, `1`, `:`, ` `, `Building`, ` `, `Rap`, `port`, ` `, `and`, ` `, `Capturing`

which is tokenized as 10 numbers:

```text
[26072, 220, 16, 25, 17283, 23097, 403, 220, 323, 220, 17013, 220, 1711]
```

*As you can see, number 220 is used to represent the white space character. There are many ways to tokenize charcters to integers. For our sample dataset, we will use tiktoken library.*

For demonstration purpose, I'll use a small textbook dataset *( from [Hugging Face](https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling))* which contains 460k characters for our training.

1. File size: 450Kb
2. Vocab size: 3,771 (means unique words/sub-words)

Our training data contains a **vocabulary size of 3,771** distinct characters. And the maximum number used to tokenize our textbook dataset is `100069`, which is mapped to a character `Clar`.

Once we have the tokenized mapping, we can find the corresponding integer index for each character in the dataset. We will utilize these assigned integer indices as tokens moving forward, rather than using entire words when interfacing with the model.

### Step 2 : Word Embeddings

To begin, let us construct a look-up table containing all the characters from our vocabulary. In essence, this table consists of a matrix filled with randomly initialized numbers.

Given the largest token number we have is `100069`, and considering a dimension of **64** *(with the original paper utilizing 512 dimensions, denoted as **d_model**)*, the resulting lookup table becomes a *100,069 × 64* matrix, this is called the **Token Embedding Look-up Table**. Represented as follows:

```text
Token Embedding Look-Up Table:
               0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0       0.625765  0.025510  0.954514  0.064349 -0.502401 -0.202555 -1.567081 -1.097956  0.235958 -0.239778  ...  0.420812  0.277596  0.778898  1.533269  1.609736 -0.403228 -0.274928  1.473840  0.068826  1.332708
1      -0.497006  0.465756 -0.257259 -1.067259  0.835319 -1.956048 -0.800265 -0.504499 -1.426664  0.905942  ...  0.008287 -0.252325 -0.657626  0.318449 -0.549586 -1.464924 -0.557690 -0.693927 -0.325247  1.243933
2       1.347121  1.690980 -0.124446 -1.682366  1.134614 -0.082384  0.289316  0.835773  0.306655 -0.747233  ...  0.543340 -0.843840 -0.687481  2.138219  0.511412  1.219090  0.097527 -0.978587 -0.432050 -1.493750
3       1.078523 -0.614952 -0.458853  0.567482  0.095883 -1.569957  0.373957 -0.142067 -1.242306 -0.961821  ... -0.882441  0.638720  1.119174 -1.907924 -0.527563  1.080655 -2.215207  0.203201 -1.115814 -1.258691
4       0.814849 -0.064297  1.423653  0.261726 -0.133177  0.211893  1.449790  3.055426 -1.783010 -0.832339  ...  0.665415  0.723436 -1.318454  0.785860 -1.150111  1.313207 -0.334949  0.149743  1.306531 -0.046524
...          ...       ...       ...       ...       ...       ...       ...       ...       ...       ...  ...       ...       ...       ...       ...       ...       ...       ...       ...       ...       ...
100064 -0.898191 -1.906910 -0.906910  1.838532  2.121814 -1.654444  0.082778  0.064536  0.345121  0.262247  ...  0.438956  0.163314  0.491996  1.721039 -0.124316  1.228242  0.368963  1.058280  0.406413 -0.326223
100065  1.354992 -1.203096 -2.184551 -1.745679 -0.005853 -0.860506  1.010784  0.355051 -1.489120 -1.936192  ...  1.354665 -1.338872 -0.263905  0.284906  0.202743 -0.487176 -0.421959  0.490739 -1.056457  2.636806
100066 -0.436116  0.450023 -1.381522  0.625508  0.415576  0.628877 -0.595811 -1.074244 -1.512645 -2.027422  ...  0.436522  0.068974  1.305852  0.005790 -0.583766 -0.797004  0.144952 -0.279772  1.522029 -0.629672
100067  0.147102  0.578953 -0.668165 -0.011443  0.236621  0.348374 -0.706088  1.368070 -1.428709 -0.620189  ...  1.130942 -0.739860 -1.546209 -1.475937 -0.145684 -1.744829  0.637790 -1.064455  1.290440 -1.110520
100068  0.415268 -0.345575  0.441546 -0.579085  1.110969 -1.303691  0.143943 -0.714082 -1.426512  1.646982  ... -2.502535  1.409418  0.159812 -0.911323  0.856282 -0.404213 -0.012741  1.333426  0.372255  0.722526

[100,069 rows x 64 columns]
```

where each line represents a character (indexed by its token number) and each column represents a dimension.

For now, you can consider a 'dimension' as a characteristic or aspect of a character. In our case, we have designated 64 dimensions, which means we will be able to understand a character's textual meaning in 64 distinct ways, such as by categorizing it as a noun, verb, adjective, and so on.

Say, now we have an example training input of **context_length** of **16** which is:

" `. By mastering the art of identifying underlying motivations and desires, we equip ourselves with` "

Now, we retrieve the embedding vector for each tokenized character (or word) by using its integer index to look up the embedding table. As a result, we obtain their respective input embeddings:

`[ 627, 1383, 88861, 279, 1989, 315, 25607, 16940, 65931, 323, 32097, 11, 584, 26458, 13520, 449]`

In the transformer architecture, multiple input sequences are processed simultaneously in parallel, often referred to as multiple batches. Let's set our **batch_size** to be **4**. Therefore, we will process four randomly selected sentences as our inputs at once.

```text
Input Sequence Batch:
       0     1      2      3     4      5      6      7      8      9      10     11     12     13     14     15
0    627  1383  88861    279  1989    315  25607  16940  65931    323  32097     11    584  26458  13520    449
1  15749   311   9615   3619   872   6444      6   3966     11  10742     11    323  32097     13   3296  22815
2  13189   315   1701   5557   304   6763    374  88861   7528  10758   7526     13   4314   7526   2997   2613
3    323  6376   2867  26470  1603  16661    264  49148    627     18     13  81745  48023  75311   7246  66044

[4 rows x 16 columns]
```

*each row represents a sentence; each column is the character from 0th to 15th position of that sentence.*

In a result, we now have a matrix representing 4 batches of 16 characters inputs. The shape of this matrix is **(batch_size, context_length)** = **[4, 16]**.

To recap, we defined an input embedding lookup table as a matrix of size *100,069 × 64* earlier. The next step is to take our input sequences matrix and map it onto this embedding matrix to obtain our **Input Embedding**.

Here, we will focus on breaking down each individual row of our input sequence matrix, starting with the first row. First, we reshape this opening row from its original dimensions of (1, context_length) = [1, 16] to a fresh format of (context_length, 1) = [16, 1]. Subsequently, we overlay this restructured row upon our previously established embedding matrix sized (vocab_size, d_model) = [100069, 64], thereby substituting the matching embedding vector for every single character present inside the given context window. The resulting output is a matrix with a shape of **(context_length, d_model) = [16, 64]**.

**First row of input sequence batch:**

```text
Input Embedding:
          0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0   1.051807 -0.704369 -0.913199 -1.151564  0.582201 -0.898582  0.984299 -0.075260 -0.004821 -0.743642  ...  1.151378  0.119595  0.601200 -0.940352  0.289960  0.579749  0.428623  0.263096 -0.773865 -0.734220
1  -0.293959 -1.278850 -0.050731  0.862562  0.200148 -1.732625  0.374076 -1.128507  0.281203 -1.073113  ... -0.062417 -0.440599  0.800283  0.783043  1.602350 -0.676059 -0.246531  1.005652 -1.018667  0.604092
2  -0.292196  0.109248 -0.131576 -0.700536  0.326451 -1.885801 -0.150834  0.348330 -0.777281  0.986769  ...  0.382480  1.315575 -0.144037  1.280103  1.112829  0.438884 -0.275823 -2.226698  0.108984  0.701881
3   0.427942  0.878749 -0.176951  0.548772  0.226408 -0.070323 -1.865235  1.473364  1.032885  0.696173  ...  1.270187  1.028823 -0.872329 -0.147387 -0.083287  0.142618 -0.375903 -0.101887  0.989520 -0.062560
4  -1.064934 -0.131570  0.514266 -0.759037  0.294044  0.957125  0.976445 -1.477583 -1.376966 -1.171344  ...  0.231112  1.278687  0.254688  0.516287  0.621753  0.219179  1.345463 -0.927867  0.510172  0.656851
5   2.514588 -1.001251  0.391298 -0.845712  0.046932 -0.036732  1.396451  0.934358 -0.876228 -0.024440  ...  0.089804  0.646096 -0.206935  0.187104 -1.288239 -1.068143  0.696718 -0.373597 -0.334495 -0.462218
6   0.498423 -0.349237 -1.061968 -0.093099  1.374657 -0.512061 -1.238927 -1.342982 -1.611635  2.071445  ...  0.025505  0.638072  0.104059 -0.600942 -0.367796 -0.472189  0.843934  0.706170 -1.676522 -0.266379
7   1.684027 -0.651413 -0.768050  0.599159 -0.381595  0.928799  2.188572  1.579998 -0.122685 -1.026440  ... -0.313672  1.276962 -1.142109 -0.145139  1.207923 -0.058557 -0.352806  1.506868 -2.296642  1.378678
8  -0.041210 -0.834533 -1.243622 -0.675754 -1.776586  0.038765 -2.713090  2.423366 -1.711815  0.621387  ... -1.063758  1.525688 -1.762023  0.161098  0.026806  0.462347  0.732975  0.479750  0.942445 -1.050575
9   0.708754  1.058510  0.297560  0.210548  0.460551  1.016141  2.554897  0.254032  0.935956 -0.250423  ... -0.552835  0.084124  0.437348  0.596228  0.512168  0.289721 -0.028321 -0.932675 -0.411235  1.035754
10 -0.584553  1.395676  0.727354  0.641352  0.693481 -2.113973 -0.786199 -0.327758  1.278788 -0.156118  ...  1.204587 -0.131655 -0.595295 -0.433438 -0.863684  3.272247  0.101591  0.619058 -0.982174 -1.174125
11 -0.753828  0.098016 -0.945322  0.708373 -1.493744  0.394732  0.075629 -0.049392 -1.005564  0.356353  ...  2.452891 -0.233571  0.398788 -1.597272 -1.919085 -0.405561 -0.266644  1.237022  1.079494 -2.292414
12 -0.611864  0.006810  1.989711 -0.446170 -0.670108  0.045619 -0.092834  1.226774 -1.407549 -0.096695  ...  1.181310 -0.407162 -0.086341 -0.530628  0.042921  1.369478  0.823999 -0.312957  0.591755  0.516314
13 -0.584553  1.395676  0.727354  0.641352  0.693481 -2.113973 -0.786199 -0.327758  1.278788 -0.156118  ...  1.204587 -0.131655 -0.595295 -0.433438 -0.863684  3.272247  0.101591  0.619058 -0.982174 -1.174125
14 -1.174090  0.096075 -0.749195  0.395859 -0.622460 -1.291126  0.094431  0.680156 -0.480742  0.709318  ...  0.786663  0.237733  1.513797  0.296696  0.069533 -0.236719  1.098030 -0.442940 -0.583177  1.151497
15  0.401740 -0.529587  3.016675 -1.134723 -0.256546 -0.219896  0.637936  2.000511 -0.418684 -0.242720  ... -0.442287 -1.519394 -1.007496 -0.517480  0.307449 -0.316039 -0.880636 -1.424680 -1.901644  1.968463

[16 rows x 64 columns]
```

*matrix shows one of the four rows after mapping*

And we do the same to the rest of 3 rows, in the end we have 4 sets x [16 rows x 64 columns].

This results in the **Input Embedding** matrix with shape of **(batch_size, context_length, d_model)** = **[4, 16, 64]**.

In essence, providing each word with a unique embedding allows the model to accommodate variations in language and manage words that have multiple meanings or forms.

Let us move forward with the understanding that our input embedding matrix serves as the expected input format for our model, even if we do not yet fully grasp the underlying mathematical principles at play.

### Step 3 : Positional Encoding

In my opinion, positional encoding is the most challenging concept to grasp in the transformer architecture.

To summarize what positional encoding solves:

1. We want each word to carry some information about its position in the sentence.
2. We want the model to treat words that appear close to each other as “close” and words that are distant as “distant”.
3. We want the positional encoding to represent a pattern that can be learned by the model.

The position encoding describes the location or position of an entity in a sequence so that each position is assigned a unique representation.

The position encoding is another vector of numbers that is added to the input embedding of each tokenized character. The position encoding is a sine wave and a cosine wave with a frequency that varies based on the position of the tokenized character.

In original paper, the method introduced to calculate the position encoding is:

```python

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

```

where `pos` is the position, and `i` is from 0 to d_model/2. `d_model` is the model dimension we defined when training the model *(in our case it's 64, in original paper they use 512)*.

**In fact, this positional encoding matrix just created once and reuse for every input sequence.**

Let's take a look at the positional encoding matrix:

```text
Position Embedding Look-Up Table:
          0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0   0.000000  1.000000  0.000000  1.000000  0.000000  1.000000  0.000000  1.000000  0.000000  1.000000  ...  0.000000  1.000000  0.000000  1.000000  0.000000  1.000000  0.000000  1.000000  0.000000  1.000000
1   0.841471  0.540302  0.681561  0.731761  0.533168  0.846009  0.409309  0.912396  0.310984  0.950415  ...  0.000422  1.000000  0.000316  1.000000  0.000237  1.000000  0.000178  1.000000  0.000133  1.000000
2   0.909297 -0.416147  0.997480  0.070948  0.902131  0.431463  0.746904  0.664932  0.591127  0.806578  ...  0.000843  1.000000  0.000632  1.000000  0.000474  1.000000  0.000356  1.000000  0.000267  1.000000
3   0.141120 -0.989992  0.778273 -0.627927  0.993253 -0.115966  0.953635  0.300967  0.812649  0.582754  ...  0.001265  0.999999  0.000949  1.000000  0.000711  1.000000  0.000533  1.000000  0.000400  1.000000
4  -0.756802 -0.653644  0.141539 -0.989933  0.778472 -0.627680  0.993281 -0.115730  0.953581  0.301137  ...  0.001687  0.999999  0.001265  0.999999  0.000949  1.000000  0.000711  1.000000  0.000533  1.000000
5  -0.958924  0.283662 -0.571127 -0.820862  0.323935 -0.946079  0.858896 -0.512150  0.999947 -0.010342  ...  0.002108  0.999998  0.001581  0.999999  0.001186  0.999999  0.000889  1.000000  0.000667  1.000000
6  -0.279415  0.960170 -0.977396 -0.211416 -0.230368 -0.973104  0.574026 -0.818837  0.947148 -0.320796  ...  0.002530  0.999997  0.001897  0.999998  0.001423  0.999999  0.001067  0.999999  0.000800  1.000000
7   0.656987  0.753902 -0.859313  0.511449 -0.713721 -0.700430  0.188581 -0.982058  0.800422 -0.599437  ...  0.002952  0.999996  0.002214  0.999998  0.001660  0.999999  0.001245  0.999999  0.000933  1.000000
8   0.989358 -0.145500 -0.280228  0.959933 -0.977262 -0.212036 -0.229904 -0.973213  0.574318 -0.818632  ...  0.003374  0.999994  0.002530  0.999997  0.001897  0.999998  0.001423  0.999999  0.001067  0.999999
9   0.412118 -0.911130  0.449194  0.893434 -0.939824  0.341660 -0.608108 -0.793854  0.291259 -0.956644  ...  0.003795  0.999993  0.002846  0.999996  0.002134  0.999998  0.001600  0.999999  0.001200  0.999999
10 -0.544021 -0.839072  0.937633  0.347628 -0.612937  0.790132 -0.879767 -0.475405 -0.020684 -0.999786  ...  0.004217  0.999991  0.003162  0.999995  0.002371  0.999997  0.001778  0.999998  0.001334  0.999999
11 -0.999990  0.004426  0.923052 -0.384674 -0.097276  0.995257 -0.997283 -0.073661 -0.330575 -0.943780  ...  0.004639  0.999989  0.003478  0.999994  0.002609  0.999997  0.001956  0.999998  0.001467  0.999999
12 -0.536573  0.843854  0.413275 -0.910606  0.448343  0.893862 -0.940067  0.340989 -0.607683 -0.794179  ...  0.005060  0.999987  0.003795  0.999993  0.002846  0.999996  0.002134  0.999998  0.001600  0.999999
13  0.420167  0.907447 -0.318216 -0.948018  0.855881  0.517173 -0.718144  0.695895 -0.824528 -0.565821  ...  0.005482  0.999985  0.004111  0.999992  0.003083  0.999995  0.002312  0.999997  0.001734  0.999998
14  0.990607  0.136737 -0.878990 -0.476839  0.999823 -0.018796 -0.370395  0.928874 -0.959605 -0.281349  ...  0.005904  0.999983  0.004427  0.999990  0.003320  0.999995  0.002490  0.999997  0.001867  0.999998
15  0.650288 -0.759688 -0.968206  0.250154  0.835838 -0.548975  0.042249  0.999107 -0.999519  0.031022  ...  0.006325  0.999980  0.004743  0.999989  0.003557  0.999994  0.002667  0.999996  0.002000  0.999998

[16 rows x 64 columns]
```

Let's talk a bit more on positional encoding tricks.

As far as I understand, the positional values are established concerning their relative positions within a sequence. Moreover, due to having a consistent context length for every input sentence, it enables us to recycle identical positional encoding throughout various inputs. Therefore, it becomes imperative to create sequential numbers cautiously to prevent excessive magnitude from negatively impacting input embeddings, ensuring adjacent positions exhibit minor discrepancies and distant ones showcase larger distinctions between them.

Using a combination of sine and cosine vectors, the model sees a positional encoding vector independent of word embedding without confusing the input embedding (semantic) information. It’s hard to imagine how this works inside the neuron network, but it works.

We can visualize our position embedding numbers and look at the patterns.

![Pe 64dim|400](images/pe-64dim.png)

*Each vertical line is our dimension from 0 to 64; each row represents a character.* *The values are between -1 and 1 since they are from sine and cosine functions. Darker colors indicate values closer to -1, and brighter colors are closer to 1. Green colors indicate values in between.*

Let's go back to our positional encoding matrix, as you can see, this positional encoding table has the same shape as each batch in the input embedding table [4, **16, 64**], they are both **(context_length, d_model)** = **[16, 64]**.

Since two matrices with same shape can be summed together, we then can add the positional information to each of the input embedding rows to get the **Final Input Embedding** matrix.

```text
batch 0:
          0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0   1.051807  0.295631 -0.913199 -0.151564  0.582201  0.101418  0.984299  0.924740 -0.004821  0.256358  ...  1.151378  1.119595  0.601200  0.059648  0.289960  1.579749  0.428623  1.263096 -0.773865  0.265780
1   0.547512 -0.738548  0.630830  1.594323  0.733316 -0.886616  0.783385 -0.216111  0.592187 -0.122698  ... -0.061995  0.559401  0.800599  1.783043  1.602587  0.323941 -0.246353  2.005651 -1.018534  1.604092
2   0.617101 -0.306899  0.865904 -0.629588  1.228581 -1.454339  0.596070  1.013263 -0.186154  1.793348  ...  0.383324  2.315575 -0.143404  2.280102  1.113303  1.438884 -0.275467 -1.226698  0.109251  1.701881
3   0.569062 -0.111243  0.601322 -0.079154  1.219661 -0.186289 -0.911600  1.774332  1.845533  1.278927  ...  1.271452  2.028822 -0.871380  0.852612 -0.082575  1.142617 -0.375369  0.898113  0.989920  0.937440
4  -1.821736 -0.785214  0.655805 -1.748969  1.072516  0.329445  1.969725 -1.593312 -0.423386 -0.870206  ...  0.232799  2.278685  0.255953  1.516287  0.622701  1.219178  1.346175  0.072133  0.510705  1.656851
5   1.555663 -0.717588 -0.179829 -1.666574  0.370867 -0.982811  2.255347  0.422208  0.123719 -0.034782  ...  0.091912  1.646094 -0.205354  1.187103 -1.287054 -0.068144  0.697607  0.626403 -0.333828  0.537782
6   0.219007  0.610934 -2.039364 -0.304516  1.144289 -1.485164 -0.664902 -2.161820 -0.664487  1.750649  ...  0.028036  1.638068  0.105957  0.399056 -0.366373  0.527810  0.845001  1.706170 -1.675722  0.733621
7   2.341013  0.102489 -1.627363  1.110608 -1.095316  0.228369  2.377153  0.597940  0.677737 -1.625878  ... -0.310720  2.276958 -1.139895  0.854859  1.209583  0.941441 -0.351562  2.506867 -2.295708  2.378678
8   0.948148 -0.980033 -1.523850  0.284180 -2.753848 -0.173272 -2.942995  1.450153 -1.137498 -0.197246  ... -1.060385  2.525683 -1.759494  1.161095  0.028703  1.462346  0.734397  1.479749  0.943511 -0.050575
9   1.120872  0.147380  0.746753  1.103982 -0.479273  1.357801  1.946789 -0.539822  1.227215 -1.207067  ... -0.549040  1.084117  0.440194  1.596224  0.514303  1.289719 -0.026721  0.067324 -0.410035  2.035753
10 -1.128574  0.556604  1.664986  0.988980  0.080544 -1.323841 -1.665967 -0.803163  1.258105 -1.155904  ...  1.208804  0.868336 -0.592132  0.566557 -0.861313  4.272244  0.103369  1.619057 -0.980840 -0.174126
11 -1.753818  0.102441 -0.022270  0.323699 -1.591020  1.389990 -0.921654 -0.123053 -1.336139 -0.587427  ...  2.457530  0.766419  0.402266 -0.597278 -1.916476  0.594436 -0.264688  2.237020  1.080961 -1.292415
12 -1.148437  0.850664  2.402985 -1.356776 -0.221765  0.939481 -1.032902  1.567763 -2.015232 -0.890874  ...  1.186370  0.592825 -0.082546  0.469365  0.045767  2.369474  0.826133  0.687041  0.593355  1.516313
13 -0.164386  2.303123  0.409138 -0.306666  1.549362 -1.596800 -1.504343  0.368137  0.454260 -0.721938  ...  1.210069  0.868330 -0.591184  0.566554 -0.860601  4.272243  0.103903  1.619056 -0.980440 -0.174127
14 -0.183482  0.232812 -1.628186 -0.080981  0.377364 -1.309922 -0.275964  1.609030 -1.440347  0.427969  ...  0.792566  1.237715  1.518224  1.296686  0.072853  0.763276  1.100520  0.557057 -0.581310  2.151496
15  1.052028 -1.289275  2.048469 -0.884570  0.579293 -0.768871  0.680185  2.999618 -1.418203 -0.211697  ... -0.435962 -0.519414 -1.002752  0.482508  0.311006  0.683955 -0.877969 -0.424683 -1.899643  2.968462

[16 rows x 64 columns]

batch 1:
          0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0  -0.264236  0.965681  1.909974 -0.338721 -0.554196  0.254583 -0.576111  1.766522 -0.652587  0.455450  ... -1.016426  0.458762 -0.513290  0.618411  0.877229  2.526591  0.614551  0.662366 -1.246907  1.128066
1   1.732205 -0.858178  0.324008  1.022650 -1.172865  0.513133 -0.121611  2.630085  0.072425  2.332296  ...  0.737660  1.988225  2.544661  1.995471  0.447863  3.174428  0.444989  0.860426  2.137797  1.537580
2  -1.348308 -1.080221  1.753394  0.156193  0.440652  1.015287 -0.790644  1.215537  2.037030  0.476560  ...  0.296941  1.100837 -0.153194  1.329375 -0.188958  1.229344 -1.301919  0.938138 -0.860689 -0.860137
3   0.601103 -0.156419  0.850114 -0.324190 -0.311584 -2.232454 -0.903112  0.242687  0.801908  2.502464  ... -0.397007  1.150545 -0.473907  0.318961 -1.970126  1.967961 -0.186831  0.131873  0.947445 -0.281573
4  -1.821736 -0.785214  0.655805 -1.748969  1.072516  0.329445  1.969725 -1.593312 -0.423386 -0.870206  ...  0.232799  2.278685  0.255953  1.516287  0.622701  1.219178  1.346175  0.072133  0.510705  1.656851
5   1.555663 -0.717588 -0.179829 -1.666574  0.370867 -0.982811  2.255347  0.422208  0.123719 -0.034782  ...  0.091912  1.646094 -0.205354  1.187103 -1.287054 -0.068144  0.697607  0.626403 -0.333828  0.537782
6   0.599841  0.943214 -1.397184 -0.607349 -0.333995 -1.222589 -0.731189 -0.997706  1.848611  0.254238  ...  0.340986  1.383113  1.674592  2.229903 -0.157415  0.362868 -0.493762  1.904136  0.027903  1.196017
7   0.072234  1.386670 -0.985962 -1.184486  0.958293 -0.295773 -1.529277 -0.727844  1.510503  1.268154  ... -0.356459  0.382331  0.138104 -0.360916 -0.638448  1.305404 -0.756442  0.299150  0.154600 -0.466154
8  -0.008645 -1.066763 -0.716555  2.148885 -0.709739 -0.137266  0.385401  0.699139  1.907906 -2.357567  ...  0.490190 -1.215412  1.216459  0.659227 -0.282908 -0.912266  0.595569  1.210701  0.737407  0.801672
9  -0.006332 -0.949928  0.192689  3.158421 -1.292153 -0.830248  0.966141 -2.056514  0.042364  1.485927  ...  0.480763 -0.318554  0.005837  3.031636 -0.448117  1.059403  0.598106  0.871427  0.327321  1.090921
10 -1.152681 -0.710162 -0.456591 -0.468090 -0.292566  0.747535 -0.149907 -0.395523  0.170872 -2.372754  ... -1.267461  0.043283 -0.114980  1.083042 -0.288776  1.442318  0.775591  0.728716 -0.576776 -0.727257
11 -0.955986 -0.277475  0.946888 -0.242687  1.257744  0.369994  0.460073  0.728078 -0.165204 -0.761762  ... -0.307983  2.078995 -1.067792  1.805637  0.608968  1.722982 -0.371174 -0.603182  0.285387  1.112932
12 -0.844347  0.883224  1.222388 -0.811387 -0.593557  0.157268 -0.650315  1.289236 -1.472027 -0.447092  ... -0.536433  2.465097 -0.822905  1.272786  0.703664  2.687270 -0.924388  0.596134 -0.367138  0.812242
13  0.776470  1.549248 -0.239693  0.133783  0.767255  1.996130 -0.436228 -0.327975 -0.650743  0.507769  ... -0.821793  1.387792 -1.052105  2.123603  1.421092  2.066746 -0.747766  0.627081 -1.749071 -0.679443
14  1.277579  0.653945  0.045632 -0.409790  0.829708  0.249433 -0.682051  0.601958 -1.932014 -2.077397  ...  0.160611  1.037856  0.656832  0.992817 -0.684056  1.031199 -0.180866  4.579140 -1.123555  0.181580
15  0.356328 -2.038538 -1.018938  1.112716  1.035987 -2.281600  0.416325 -0.129400 -0.718316 -1.042091  ... -0.056092  0.559381  0.805026  1.783032  1.605907  0.323934 -0.243863  2.005648 -1.016667  1.604090

[16 rows x 64 columns]

batch 2:
          0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0   0.645854  1.291073 -1.588931  1.814376 -0.185270  0.846816 -1.686862  0.982995 -0.973108  1.297203  ...  0.852600  1.533231  0.692729  2.437029 -0.178137  0.493413  0.597484  1.909155  1.257821  2.644325
1   1.732205 -0.858178  0.324008  1.022650 -1.172865  0.513133 -0.121611  2.630085  0.072425  2.332296  ...  0.737660  1.988225  2.544661  1.995471  0.447863  3.174428  0.444989  0.860426  2.137797  1.537580
2   3.298391 -0.363908  0.376535 -0.276692  1.262433 -0.595659  1.694541  0.542514 -0.464756  0.368460  ... -0.169474  1.420809  0.304488  1.689731 -1.128037 -0.024476 -1.356808  2.160992 -2.110703 -0.472404
3   0.626955 -2.988524  0.915578  1.123503  0.635983  0.078006  0.466728 -0.930765  2.189286  1.505499  ...  2.496649  1.691578  0.642664  2.089205  1.926187  1.185045 -0.969952  0.666007 -0.030641  0.667574
4   0.396447 -2.116415  0.384262 -1.632779  0.859029 -0.726599  2.121946 -1.314046  0.744388 -0.227106  ... -1.937352  2.378620  0.029220  1.215336 -0.405487 -0.834419 -1.219825  0.000676 -0.821293  0.340797
5  -2.133014  0.379737 -1.320323 -0.425003 -0.298524 -2.237205  0.953327  0.168006  0.519205  0.698976  ...  0.788771  1.237731  1.515378  1.296695  0.070718  0.763281  1.098920  0.557059 -0.582510  2.151497
6  -0.390918  0.634039 -1.350461  0.032129  0.106428  0.370410  1.292387  0.986316 -0.095396  0.555067  ... -1.792372 -0.357599  0.912276  0.088746  0.866950  0.927208 -0.381643  2.532119  0.464615 -1.044299
7  -0.407947  0.622332 -0.345048 -0.247587 -0.419677  0.256695  1.165026 -2.459640 -0.576545 -1.770781  ...  0.234064  2.278682  0.256901  1.516285  0.623413  1.219177  1.346708  0.072133  0.511105  1.656851
8   3.503946 -1.146751  0.111070  0.114221 -0.930330 -0.248769  1.166547 -0.038856 -0.301910 -0.843072  ...  0.093177  1.646091 -0.204405  1.187101 -1.286342 -0.068145  0.698141  0.626402 -0.333428  0.537781
9  -1.946920 -0.443788  0.560103  3.584257 -0.134643 -1.538940 -1.059084 -0.128679  2.503847 -2.244587  ... -0.643552  1.608934 -0.488734 -0.291253  1.633294 -0.018763  0.696360 -0.657761  0.692395  1.741288
10  0.376520  0.583786 -0.705047  0.855548  0.471473  0.687240 -0.605646  0.463047  1.619052 -1.894214  ... -0.688652  1.974150 -1.399412  2.567682 -0.050040  1.782055 -0.297912  2.366196 -1.888527  0.635260
11 -0.109256 -1.394054  0.565499 -0.093785 -1.803309  0.662382 -1.528203  1.644028 -0.569133  0.438101  ...  0.741877  1.988214  2.547823  1.995465  0.450234  3.174424  0.446768  0.860424  2.139130  1.537579
12 -1.553993 -0.983421  0.392842 -1.473186  1.530387  1.894017 -0.732786 -1.601045 -0.740344  0.245303  ... -0.328828  3.013883  1.178296  1.263333  0.284824  0.791874  2.402131 -0.231270 -1.025411  0.178748
13 -0.757965  1.771306  0.805440 -0.509121  1.212250  0.388750 -0.606959  2.352489 -2.445346 -0.103223  ...  0.425556  1.783019  0.698336  1.871530  2.314023  0.424368 -1.002745  0.983784 -0.090133  0.905337
14 -0.183482  0.232812 -1.628186 -0.080981  0.377364 -1.309922 -0.275964  1.609030 -1.440347  0.427969  ...  0.792566  1.237715  1.518224  1.296686  0.072853  0.763276  1.100520  0.557057 -0.581310  2.151496
15 -0.151101 -0.257150 -0.478131 -1.170082  1.318685 -0.188166  0.146375  2.895475 -0.918949 -0.305261  ...  1.623350  1.656103 -0.600456  1.039260 -1.944202  0.894911  1.409396  1.722673 -0.172070  2.265543

[16 rows x 64 columns]

batch 3:
          0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0   0.377847 -0.380613  1.958640  0.224087 -0.420293  0.915635 -1.077748  1.255988 -0.223147  0.977568  ... -1.290532  1.460963  1.365088 -2.037483 -2.213841  1.039091 -2.129649  0.108403 -0.356996  2.239356
1   0.527961  0.342787  0.096746  0.885016  0.706699  2.873656  0.139732  0.497379 -0.009022 -0.147825  ... -0.409913  0.785146 -0.138166  2.041000  0.277500  1.578947 -1.535113  0.912230 -0.312735  0.540365
2   1.054965 -0.134411  2.155045 -0.188724  0.651576 -0.265663 -0.777263  0.571080  1.508661  1.021718  ...  0.762458  2.297400 -0.624743 -0.979212  2.024008  1.295633  0.208825  0.953138 -2.962624  1.586901
3  -1.032970 -0.893918  0.029077 -0.232068  0.370793 -1.407092  1.048066  0.981123  0.331907  1.292072  ...  0.787928  1.237732  1.514746  1.296695  0.070244  0.763281  1.098564  0.557060 -0.582777  2.151497
4  -0.980037 -1.014605  1.875135 -2.459635  0.486067 -0.941092  1.205490  1.248531  1.801383  0.576983  ...  0.192097  1.784109 -0.201023  0.405095  0.982041  1.927637  0.008535  1.063376 -1.439787  2.967185
5  -0.369996 -1.151058 -0.126222  0.768431  0.107524 -0.481010  2.056029 -0.872815  1.522675 -0.440916  ...  0.246007 -1.032684  0.572565  0.944744  0.790383 -0.034063 -1.704374 -0.053319  1.739537  2.381506
6  -0.555136 -0.284736 -0.162689 -1.542923 -1.619371 -2.014224  0.957231 -0.338164  1.353500 -2.048436  ...  0.180549 -0.598603  0.427175  1.845072  0.924364 -0.013093 -0.054108 -0.082885 -0.719218  0.960552
7   0.548834  1.130444  1.207497  0.565839 -1.814344 -0.111523  0.480270 -1.741823  1.451116 -0.977640  ...  1.692325 -0.708754 -0.747591  1.373189 -0.224415 -0.074035 -0.323435  2.001849 -1.102584  1.644658
8   0.117209 -0.905490  0.272336  0.994848  0.648951  0.354459 -0.731171 -1.641071 -0.966286 -0.837498  ...  0.294006  1.008774  1.376944  2.969555  0.997452  2.076708  0.631358  1.080600  0.075384  1.819302
9   0.557786 -0.629395  1.606758  0.633762 -1.190379 -0.355466 -2.132275 -0.887707  1.208793 -0.741505  ...  0.765410  2.297393 -0.622529 -0.979216  2.025668  1.295631  0.210070  0.953136 -2.961691  1.586900
10  1.107697 -2.050459  1.399869  1.271179 -1.391529  1.103020 -0.910370 -0.398901 -0.803458 -2.081302  ...  1.462017 -0.115730  0.171052  0.594118  0.514388  1.593223  0.064085 -0.029184 -0.044621  1.206415
11 -1.771933  0.469475  0.961730  0.002798  1.386089  0.250342 -0.062900 -0.569053 -2.149857 -0.519952  ... -0.725692 -0.727693 -0.178683  1.675822 -0.401712  1.109331  0.980627 -0.357667 -0.484853  0.208340
12 -1.518213  1.899549 -0.320427 -0.929415 -0.701020  0.727833 -2.764498  0.612756  0.041370 -1.599998  ... -0.136314  1.068995  0.635501  0.765369  0.270007  0.319588 -0.652992  1.322658  1.724227  2.343042
13  0.094923  0.575470 -0.852224 -2.098593  0.998579  0.347285 -0.467688  0.773722 -1.664829 -0.412623  ... -1.274262  0.454381 -1.142107  1.853844 -1.912537  0.544311  0.667555 -1.187468  1.291108  2.275956
14 -0.183482  0.232812 -1.628186 -0.080981  0.377364 -1.309922 -0.275964  1.609030 -1.440347  0.427969  ...  0.792566  1.237715  1.518224  1.296686  0.072853  0.763276  1.100520  0.557057 -0.581310  2.151496
15  2.053710 -2.769740 -0.148796  0.983717 -0.038190 -0.655360  1.826909 -0.332533 -1.036128 -1.001430  ...  0.674310  0.695848 -0.181635  1.051397 -0.884897  1.590696 -1.375117  0.596254 -0.651398  0.797715

[16 rows x 64 columns]
```

*the final input embeddings to be fed to the Transformer decoder blocks for training.*

This final result matrix is called **Position-wise Input Embedding** which in a shape of **(batch_size, context_length, d_model) = [4, 16, 64]**.

This is all about Positional Encoding.

But why use sine and cosine function to encode position? Why not just a random number? Why does summing the two numbers can contain both its meaning and position information? Well, I had the exact same wonderment at the beginning. However, I discovered that it isn't necessary to fully comprehend its underlying mathematics in order to train a model. Therefore, if you are eager for detailed explanations, please refer to the separate section or watch my video clips. I will leave it at that and proceed to the next step.

![Done and start 1|400](images/done-and-start-1.png)

So far we've been covered the input encoding and positional encoding parts of the model. Let's move to the Transformer Block.

### Step 4 : Transformer Block

![Transformer block|300](images/transformer-block.png)

A Transformer block is a stack of three layers: **a masked multi-head attention** mechanism, two **normalization** layers and a **feed-forward network**.

The masked multi-head attention is a set of self-attentions, each of which is called a head. So let's first look at the self-attention mechanism.

### 4.1 Multi-Head Attention Overview

Transformers get their strength from something called self-attention. With self-attention, the model pays close attention to the most critical parts of the input. Each part is called a head.

This is how a head works: A head works by processing the input through three unique layers called queries (Q), keys (K), and values (V). It starts by comparing Q and K, adjusting the results, and then using these comparisons to create a set of scores showing what's important. These scores are then used to weigh the information in V, giving more attention to the important parts. The head's learning comes from adjusting the settings in these Q, K, and V layers over time.

Multi-head attention simply consists of several individual heads stacked together. All heads receive the exact same input, although they employ their own specific sets of weights during computation. After processing the input, the outputs from all the heads are concatenated and then passed through a linear layer.

Following figure provides a visual representation of the processes within a head, and details in Multi-head Attention block.

![Attention block step|600](images/attention-block-step.png)

In order to perform the attetion calculation, let's bring the formula from original paper "Attention is all you need":

![Attention formula|500](images/attention_formula.png)

From the formula, we first require three matrices: Q (queries), K (keys), and V (values). To compute the attention scores, we need to perform the following steps:

1. multiply Q by K transpose (denoted as K^T)
2. divide by the square root of dimension of K
3. apply softmax function
4. multiply by V

We'll go through one by one.

### 4.2 Prepare Q,K,V

The first step to calculating attention is to acquire the Q, K, and V matrices, representing query, key, and value. These three values will be used in our attention layer to calculate the attention probabilities(weights). These are determined by applying our **Position-wise Input Embedding** matrix from previous step, denoted as **X**, to three distinct linear layers labeled **Wq**, **Wk**, and **Wv** *(all values are randomly assigned first and learnable)*. The output of each linear layer is then split into a number of heads, denoted as **num_heads**, here we choose **4** heads.

The Wq, Wk, Wv are three matrices defined with dimension of (d_model, d_model) = [64, 64]. All values are randomly assigned. This in neural network is called a **linear layer** or **trainable parameters**. The trainable parameters are the values that the model will learn and self-update during training.

To obtain our Q,K,V values, we do matrix multiplication between our input embedding matrix X and each of the three matrices *Wq, Wk, Wv* *(once again, their initial values are randomly assigned)*.

- **Q = *X\*Wq***
- **K = *X\*Wk***
- **V = *X\*Wv***

The calculation(matrix multiplication) logic of the above function:

**X** is in shape of (batch_size, context_length, d_model) = **[4, 16, 64]**, we break it into **4** sub-matrices of shape **[16, 64]**. While *Wq, Wk, Wv* are in shape of (d_model, d_model) = **[64, 64]**. We can do matrix multiplication on each of the **4** X's sub-matrix against Wq, Wk, Wv.

If you recall linear algebra, the multiplication of two matrices is only possible when the number of columns in the first matrix is equal to the number of rows in the second matrix. In our case, the number of columns in X are 64, and the number of rows in *Wq, Wk, Wv* are also 64. Therefore, the multiplication is possible.

The matrix multiplication result in shape of **4** sub-matrices of shape **[16, 64]**, which can be combined expressed as (batch_size, context_length, d_model) = **[4, 16, 64]**.

Now, we have our **Q, K, V** matrices in shape of **(batch_size, context_length, d_model) = [4, 16, 64]**. Next we need to split them into multiple heads. This is why the transformer architecture name it as **Multi-Head Attention**.

Splitting heads simply means out of the 64 dimensions of our d_model, we cut them into multiple heads, each head contains a certain number of dimensions. Each head will be able to learn certain patterns or semantics of the input.

Let's say we set our **num_heads** to be **4** as well. This means we will split our **Q, K, V** matrices of shape **[4, 16, 64]** into multiple sub-matrices.

The actual splitting is done by reshaping the last dimension of **64** into **4** sub-dimensions of **16**.

Each **Q, K, V** matrices transformed from shape **[4, 16, 64]** to **[4, 16, 4, 16]**. The last two dimensions are the heads. In other words, it transformed from:

***[batch_size, context_length, d_model]***

to:

***[batch_size, context_length, num_heads, head_size]***

![Tb 1|300](images/tb-1.png)

To understand the Q, K, and V matrices with identical shapes [4, 16, 4, 16], consider the following perspective:

***In the pipeline, there are four batches. Each batch consists of 16 tokens (words). For every token, there are 4 heads, and each head encodes 16 dimensions of semantic information.***

### 4.3 Calculate Q,K Attention

![Attention formula 0|500](images/attention_formula_0.png)

Now that we have all three matrices of Q, K and V, let’s start calculating single-head attention step by step.

From the diagram of transformer, the **Q** and **K** matrices are multiplied first.

Now, if we discard the *batch_size* from the Q and K matrices with retaining only the last three dimensions, now **Q** = **K** = **V** = **[context_length, num_heads, head_size]** = **[16, 4, 16]**.

We need to do another transpose on the first two dimensions, to make them in shape of **Q** = **K** = **V** = **[num_heads, context_length, head_size]** = **[4 ,16, 16]**. This is because we need to do matrix multiplication on the last two dimensions.

**Q \* K^T** = [4, 16, 16] \* [4, 16, 16] = [4, 16, 16]

Why do we do this? The transposition here is done to facilitate matrix multiplication between different contexts. It's more straightforward to explain with a diagram. The last two dimensions, represented as [16, 16], can be visualized as follows:

![Self attn diag|500](images/self-attn-diag.png)

This matrix, where each row and each column represents a token(word) in the context of our example sentence. The matrix multiplication is the measurement of similarity between each word and every other word in the context. The higher the value, the more similar they are.

Let me bring up one head of the attention score:

```text
[ 0.2712,  0.5608, -0.4975,  ..., -0.4172, -0.2944,  0.1899],
[-0.0456,  0.3352, -0.2611,  ...,  0.0419,  1.0149,  0.2020],
[-0.0627,  0.1498, -0.3736,  ..., -0.3537,  0.6299,  0.3374],
  ...,      ...,       ...,  ...,    ...,     ...,      ...,
  ...,      ...,       ...,  ...,    ...,     ...,      ...,
[-0.4166, -0.3364, -0.0458,  ..., -0.2498, -0.1401, -0.0726],
[ 0.4109,  1.3533, -0.9120,  ...,  0.7061, -0.0945,  0.2296],
[-0.0602,  0.2428, -0.3014,  ..., -0.0209, -0.6606, -0.3170]

[16 rows x 16 columns]
```

The numbers in this 16 by 16 matrix represent attention scores of our example sentence " `. By mastering the art of identifying underlying motivations and desires, we equip ourselves with` ".

It is easier to see as a plot:

![Qk plot 1|500](images/QK-plot-1.png)

*The horizontal axis represents one of Q's head, the vertical axis represents one of K's head, colored squares represent the similarity score between each token and each other token in the context. The darker the color, the higher the similarity.*

The similarities shown above of course don't make much sense now, because those are just from randomly assigned values. But after training, the similarity scores will be meaningful.

OK, now let's bring the batch dimension, **batch_size**, back into the Q\*K attention scores. The final result will have the shape **[batch_size, num_heads, context_length, head_size]**, which is **[4, 4, 16, 16]**.

This is the **Q\*K Attention Score** at current step.

### 4.4 Scale

![Attention formula 1|500](images/attention_formula_1.png)

The scale part is quite straightforward, we just need to divide the Q\*K^T attention score by the square root of the dimension of K.

Here, our dimension of K equals to the dimension of Q, which is d_model divided by num_heads: 64/4 = 16.

Then we take the square root of 16, which is 4. And divide the Q\*K^T attention score by 4.

The reason of doing this is to prevent the Q\*K^T attention score from being too large, which could cause the softmax function to saturate, which in turn could cause the gradient to vanish.

### 4.5 Mask

In the decoder-only transformer model, masked self-attention essentially functions as sequence padding.

Decoder could only view the previous characters, but not the future characters. So the future characters are masked out and used for calculating the attention weights.

This is very easy to understand if we visualize the plot again:

![Qk plot 2|400](images/QK-plot-2.png)

*white spaces means scores in 0, which are masked out*

The point of masking in the multi-headed attention layer is to prevent the decoder from “seeing into the future”. In our example sentence, the decoder is only allowed to see the current word and all the words that came before it.

### 4.6 Softmax

![Attention formula 2|500](images/attention_formula_2.png)

The softmax step changes numbers into a special kind of list, where the whole list adds up to one. It increases high numbers and decreases low ones, creating clear choices.

In a nutshell, the softmax function is used to convert the output of the linear layer into a probability distribution.

In modern deep learning frameworks, like PyTorch, the softmax function is a built-in function which quite straightforward to use:

```python
torch.softmax(attention_score, dim=-1)
```

This line of code will apply the softmax to all attentions scores we calculated in previous step and result in a probability distributions between 0 and 1.

Let's also bring up the same head's attention scores after applying softmax:

```text
[1.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0000, 0.0000],
[0.4059, 0.5941, 0.0000,  ..., 0.0000, 0.0000, 0.0000],
[0.3368, 0.4165, 0.2468,  ..., 0.0000, 0.0000, 0.0000],
...,
[0.0463, 0.0501, 0.0670,  ..., 0.0547, 0.0000, 0.0000],
[0.0769, 0.1974, 0.0205,  ..., 0.1034, 0.0464, 0.0000],
[0.0684, 0.0926, 0.0537,  ..., 0.0711, 0.0375, 0.0529]
```

*all the probability scores are now positive and add up to 1.*

### 4.7 Calculate V Attention

![Attention formula 3|500](images/attention_formula_3.png)

The last step is to multiply the softmax output with the V matrix.

Remember, our **V** matrix also split it into multiple heads in shape of **(batch_size, num_heads, context_length, head_size)** = **[4, 4, 16, 16]**.

While the output from previous softmax step is in shape of **(batch_size, num_heads, context_length, head_size)** = **[4, 4, 16, 16]**.

Here we perform another matrix multiplication on the last two dimensions of both matrices.

softmax_output \* **V** = [4, 4, 16, 16] \* [4, 4, 16, 16] = [4, 4, 16, 16]

The result is in shape of **[batch_size, num_heads, context_length, head_size]** = **[4, 4, 16, 16]**.

We call this result **A**.

![Tb 2|300](images/tb-2.png)

### 4.8 Concatenate and Output

The final step of our multi-head attention is to concatenate all the heads together and pass them through a linear layer.

The ideal of concatenation is to combine the information from all heads together. Thus, we need to reshape our **A** matrix from **[batch_size, num_heads, context_length, head_size]** = **[4, 4, 16, 16]** to **[batch_size, context_length, num_heads, head_size]** = **[4, 16, 4, 16]**. The reason is that we need to put `num_heads` and `head_size` back together to the last two dimensions, so will easily combine them *(by doing matrix multiplication)* back to size `d_model = 64`.

This can be easily done through PyTorch's built-in function:

```python
A = A.transpose(1, 2) # [4, 16, 4, 16] [batch_size, context_length, num_heads, head_size]
```

Next, we need to combine the last two dimensions **[num_heads, head_size]** = **[4, 16]** to **[d_model]** = **[64]**.

```python
A = A.reshape(batch_size, -1, d_model) # [4, 16, 64] [batch_size, context_length, d_model]
```

As you can see, after series of calculations our result matrix **A** is now back to the shape same as our input embedding matrix **X**, which is **[batch_size, context_length, d_model]** = **[4, 16, 64]**. Since this output result will be passed to the next layer as the input, so keeping the input and output the same shape is necessary.

But before passing it to the next layer, we need perform another linear transformation on it. This is done by doing another matrix multiplication between the concatenated matrix **A** and ***Wo***.

![Tb 3|300](images/tb-3.png)

This ***Wo*** is randomly assigned with shape **[d_model, d_model]** and will be updated during training.

Output = **A**\* ***Wo*** = [4, 16, 64] \* [64, 64] = [4, 16, 64]

The output of the linear layer is the output of the single-head attention, denoted as **output**.

***Congratulations! Now we have finished the masked multi-head attention part!*** And let's start the rest of the transformer block. Those are quite straightforward, so I will go through them quickly.

![Done and start 2|500](images/done-and-start-2.png)

### Step 5 : Residual Connection and Layer Normalization

A residual connection, sometimes referred as a skip connection, is a connection that let original input **X** bypasses one or more layers.

This is simply a summation of the original input **X** and the **output** of the multi-head attention layer. Since they are in same shape, adding them up is straightforward.

```python
output = output + X
```

After the residual connection, the process goes to layer normalization. LayerNorm is a technique that normalizes the outputs of each layer in the network. This is done by subtracting the mean and dividing by the standard deviation of the layer's outputs. This technique is used to prevent the outputs of a layer from becoming too large or too small, which can cause the network to become unstable.

This is also single line of code in PyTorch using `nn.LayerNorm` function. We will see in action in the [Let's Code LLM](#Let's%20Code%20LLM) section.

The residual connection and layer normalization are denoted as `Add & Norm` in the diagram of "Attention is All You Need"'s original paper.

### Step 6 : Feed-Forward Network

Once we have the normalized attention weights (probability scores), it will be processed through a position-wise feedforward network.

The feed-forward network (FFN) consists of two linear layers with a ReLU activation function between them. Let's see how the python code implements this:

```python
# Define Feed Forward Network
output = nn.Linear(d_model, d_model * 4)(output)
output = nn.ReLU()(output)
output = nn.Linear(d_model * 4, d_model)(output)
```

Take the ChatGPT explanation to the above code:

1. output = nn.Linear(d_model, d_model \* 4)(output): This applies a linear transformation to the incoming data, i.e., y = xA^T + b. The input and output sizes are d_model and d_model \* 4, respectively. This transformation increases the dimensionality of the input data.
2. output = nn.ReLU()(output): This applies the Rectified Linear Unit (ReLU) function element-wise. It's used as an activation function that introduces non-linearity to the model, allowing it to learn more complex patterns.
3. output = nn.Linear(d_model \* 4, d_model)(output): This applies another linear transformation, reducing the dimensionality back to d_model. This kind of "expansion then contraction" is a common pattern in neural networks.

As someone new to machine learning or LLM, like you and me, could have get lost by these explanations. I got exactly same feeling when I first encounter these terms.

*But no worries, we can understand it like this: this feed-forward network is just a standard neural network module whose input and output are both attention scores. Its purpose is to expand the dimensionality of the attention scores from 64 to 256, which makes the information more granular and enables the model to learn more complex knowledge structures. Then, it compresses the dimensions back down to 64, making it suitable for subsequent computations.*

### Step 7 : Repeat Step 4 to 6

Cool! We have finished the first transformer block. Now we need to repeat the same process for the rest of the number of transformer blocks we want to have.

In terms of heads, I quoted from HuggingChat's AI response:

> [!tip]
> GPT-2 uses 48 transformer blocks in its largest configuration (GPT-2-XL), while smaller configurations have fewer transformer blocks (36 for GPT-2-Large, 24 for GPT-2-Medium, and 12 for GPT-2-Small). Each transformer block contains a multi-head self-attention mechanism followed by position-wise feed-forward networks. These transformer blocks help the model capture long-range dependencies and generate coherent text.

By having multiple blocks, the **output** is trained and being passed into next block as input **X**, so after iterations the model can learn more complex patterns and relationships between the words in the input sequence.

### Step 8 : Output Probabilities

![Done and start 3|500](images/done-and-start-3.png)

During inference, you want to get the next predicted token from the model, but what we get so far is actually a probability distribution of all the tokens in the vocabulary. Do you still recall our vocabulary size is 3,771 in the example above? So in order to select one of the highest probability token, we will form a matrix with the size of the model dimensions **d_model** = 64 by our **vocab_size** = 3,771. This step is no difference in training than in inference.

```python
# Apply the final linear layer to get the logits
logits = nn.Linear(d_model, vocab_size)(output)
```

We call the output after this linear layer the **logits**. The logits is a matrix of shape **[batch_size, context_length, vocab_size]** = **[4, 16, 3771]**.

Then a final softmax function is used to convert the logits of the linear layer into a probability distribution.

```python
logits = torch.softmax(logits, dim=-1)
```

*Note: during training, we don't need to apply softmax function here, but instead use nn.CrossEntropy function since it build-in softmax behaviours.*

How do we look into the resulting **logits** of shape **[4, 16, 3771]**? Actually after all the calculations it's quite a simple idea:

***We have 4 batch pipelines, each pipeline contains all the 16 words in that input sequence, with each word mapped to a probability against every other word in the vocabulary.***

![Final probabilities|1864](images/final-probabilities.png)

If the model is in training, we update those probability parameters, if the model is in inference, we simply select one with the highest probability. Then everything makes sense.

### Conclusion

Typically, it can be challenging to grasp the complexities of the Transformer architecture entirely during the initial exposure. Personally, it required approximately a month for me to thoroughly comprehend every component within the system. Therefore, I would suggest reviewing additional resources listed on our reference page and gaining inspiration from other remarkable Trailblazers.

On a personal note, I find videos more effective as tutorials. To facilitate learning, I have prepared several video explanations covering concepts and hands-on coding experience related to this architecture. They shall be available shortly.

Once you feel confident about understanding the Transformer architecture, moving forward to implementing the code through a series of guided steps would be advisable. Exciting progress awaits!

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/transformer-architecture.html) · [Contents](#Contents)

## Let's Code LLM

> [!note]
> *The full structured code in this article can be downloaded from [github.com/waylandzhang/Transformer-from-scratch](https://github.com/waylandzhang/Transformer-from-scratch)*.

In this article we will implement a GPT-like transformer from scratch. We will code each section follow the steps as described in my [previous article](#Transformer%20Architecture).

So let's get started.

### Prepare the Environment

Install dependencies

```bash
pip install numpy requests torch tiktoken matplotlib pandas
```

```python
import os
import requests
import pandas as pd
import matplotlib.pyplot as plt
import math
import tiktoken
import torch
import torch.nn as nn
```

### Setup Hyperparameters

Hyperparameters are external configurations for a model that cannot be learned from the data during training. They are set before the training process begins and play a crucial role in controlling the behavior of the training algorithm and the performance of the trained models.

```python
# Hyperparameters
batch_size = 4  # How many batches per training step
context_length = 16  # Length of the token chunk each batch
d_model = 64  # The vector size of the token embeddings
num_layers = 8  # Number of transformer blocks
num_heads = 4  # Number of heads in Multi-head attention # 我们的代码中通过 d_model / num_heads = 来获取 head_size
learning_rate = 1e-3  # 0.001
dropout = 0.1 # Dropout rate
max_iters = 5000  # Total of training iterations
eval_interval = 50  # How often to evaluate the model 
eval_iters = 20  # How many iterations to average the loss over when evaluating the model
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Instead of using the cpu, we'll use the GPU if it's available.

TORCH_SEED = 1337
torch.manual_seed(TORCH_SEED)
```

### Prepare the Dataset

As in our example, we'll use a small dataset for training. The dataset is a text file containing a sales textbook. We'll use the text file to train a language model that can generate sales text.

```python
# download a sample txt file from https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/raw/main/sales_textbook.txt
if not os.path.exists('sales_textbook.txt'):
    url = 'https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/raw/main/sales_textbook.txt'
    with open('sales_textbook.txt', 'w') as f:
        f.write(requests.get(url).text)

with open('sales_textbook.txt', 'r', encoding='utf-8') as f:
    text = f.read()
```

### Step 1: Tokenization

We'll use the [tiktoken](https://github.com/openai/tiktoken) library to tokenize the dataset. The library is a fast and lightweight tokenizer that can be used to tokenize text into tokens.

```python
# Using TikToken to tokenize the source text
encoding = tiktoken.get_encoding("cl100k_base")
tokenized_text = encoding.encode(text) # size of tokenized source text is 77,919
vocab_size = len(set(tokenized_text)) # size of vocabulary is 3,771
max_token_value = max(tokenized_text)

print(f"Tokenized text size: {len(tokenized_text)}")
print(f"Vocabulary size: {vocab_size}")
print(f"The maximum value in the tokenized text is: {max_token_value}")

```

Printed output:

```text
Tokenized text size: 77919
Vocabulary size: 3771
The maximum value in the tokenized text is: 100069
```

### Step 2: Word Embedding

We'll split the dataset into training and validation sets. The training set will be used to train the model, and the validation set will be used to evaluate the model's performance.

```python
# Split train and validation
split_idx = int(len(tokenized_text) * 0.8)
train_data = tokenized_text[:split_idx]
val_data = tokenized_text[split_idx:]

# Prepare data for training batch
# Prepare data for training batch
data = train_data
idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))
x_batch = torch.stack([data[idx:idx + context_length] for idx in idxs])
y_batch = torch.stack([data[idx + 1:idx + context_length + 1] for idx in idxs])
print(x_batch.shape, x_batch.shape)
```

Printed output (the shape of the training input **x** and **y**):

```text
torch.Size([4, 16]) torch.Size([4, 16])
```

### Step 3: Positional Encoding

We'll use a simple embedding layer to convert the input tokens into vectors.

```python
# Define Token Embedding look-up table
token_embedding_lookup_table = nn.Embedding(max_token_value, d_model)

# Get X and Y embedding
x = token_embedding_lookup_table(x_batch.data)
y = token_embedding_lookup_table(y_batch.data)
```

Now, both our input x and y are of shape (batch_size, context_length, d_model).

```python
# Get x and y embedding
x = token_embedding_lookup_table(x_batch.data) # [4, 16, 64] [batch_size, context_length, d_model]
y = token_embedding_lookup_table(y_batch.data)
```

#### Apply Positional Embedding

As described in the original paper, we'll use sine and cosine to generate a positional embedding table, then add these positional information to the input embedding tokens.

```python
# Define Position Encoding look-up table
position_encoding_lookup_table = torch.zeros(context_length, d_model) # initial with zeros with shape (context_length, d_model)
position = torch.arange(0, context_length, dtype=torch.float).unsqueeze(1)
# apply the sine & cosine
div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
position_encoding_lookup_table[:, 0::2] = torch.sin(position * div_term)
position_encoding_lookup_table[:, 1::2] = torch.cos(position * div_term)
position_encoding_lookup_table = position_encoding_lookup_table.unsqueeze(0).expand(batch_size, -1, -1) #add batch to the first dimension

print("Position Encoding Look-up Table: ", position_encoding_lookup_table.shape)
```

Printed output:

```text
Position Encoding Look-up Table:  torch.Size([4, 16, 64])
```

Then, add the positional encoding into the input embedding vectors.

```python
# Add positional encoding into the input embedding vector
input_embedding_x = x + position_encoding_lookup_table # [4, 16, 64] [batch_size, context_length, d_model]
input_embedding_y = y + position_encoding_lookup_table

X = input_embedding_x

x_plot = input_embedding_x[0].detach().cpu().numpy()
print("Final Input Embedding of x: \n", pd.DataFrame(x_plot))
```

*Now, we get our **final input embedding of X**, which is the value to be fed into the transformer block:*

```text
Final Input Embedding of x: 
           0         1         2         3         4         5         6         7         8         9   ...        54        55        56        57        58        59        60        61        62        63
0  -1.782388  1.200549 -0.177262  0.278616 -1.322919  0.929397 -0.178307  1.453488 -0.216367 -2.049190  ... -0.009743  2.694576 -0.592321  1.235002  1.137691  1.076938 -1.583359  1.994682 -0.411284  2.365598
1   0.434183  2.051380  0.642167  1.294858  0.287493 -0.132648 -0.388530  0.106470  0.515283  1.686583  ...  0.423079  0.564006 -1.514647  0.263115 -2.233931  1.759137  2.413690 -0.372896  0.512504  2.831246
2   0.180579 -0.714483  0.983105 -0.944209  1.182870 -0.100558  0.807144  0.232830 -0.455422  2.246022  ...  0.056277  0.913973 -0.200273  0.688581  1.302482  2.202587 -0.980815 -0.181238  0.747766  1.742957
3  -0.249654 -3.228277 -0.017824  0.492374  0.992460 -1.281102  0.811163  0.678884  0.251492  0.319295  ...  1.329760  1.259970 -0.345209  1.030813  0.629613  1.289158  0.586766  0.970829  1.487210  0.858970
4   1.533710 -1.794257 -0.115366 -2.216147  0.143978 -2.549789  0.285271  0.908505 -1.371307  1.000596  ... -0.171948  1.476006 -0.411271  2.187133  0.580001  1.330921 -0.996333  3.353865  0.216231 -0.570538
5  -2.187219 -0.290028 -0.914946 -0.614617 -0.033163 -1.060609  2.265111 -1.180711  1.237476  0.817889  ...  1.869089  0.720627 -1.679796  1.405375  0.399367  0.725817 -0.047124 -0.977291  0.013971  0.819522
6  -1.015749  1.862600  0.785039  2.425240  0.613279 -1.725359  1.288837 -1.810941  2.514978  0.433844  ...  0.408046  1.537934 -0.192739  0.709489  0.535088 -0.347714 -2.239857 -0.033674  0.192698 -0.136556
7  -0.446721  1.136845  0.336349  1.287424  1.515973  0.814479  0.233362 -1.706994 -0.438097 -0.674278  ...  0.697751  0.913269 -0.332155 -0.149376  0.140298  2.597988  0.219866  1.489297  1.089043 -1.265491
8  -0.190227 -0.968500 -1.648937  2.915030 -3.227971 -0.739308 -0.485671 -0.869817 -0.153695 -1.206717  ...  1.403767  0.636459  0.094945 -0.747135  0.495720  0.164661 -0.610816  0.730676  0.587971  2.341617
9  -0.224795 -0.326915 -0.362390  1.489488 -0.389251 -0.362224  0.913598 -2.051510  0.778566 -0.696349  ...  0.394737  1.314234 -0.124517  1.888481  0.689187  0.396996  1.056659  0.785319  1.079981 -0.194575
10 -0.692015 -1.732475  2.214933 -1.991298 -0.398353  1.266861 -1.057534 -1.157881 -0.801310 -0.614316  ... -1.901223 -0.854748  0.163998  0.173750 -1.058628  1.532371 -0.257311  1.359694  1.033851  0.677123
11  0.713966 -0.232073  2.291222  0.224710 -1.199412  0.022869 -1.532023 -0.403545 -0.262371 -1.097961  ...  1.827974  0.126189  1.134699  0.425639 -1.347956  0.086310 -0.774953  1.218501 -1.761807  0.117464
12 -0.468460  1.830461  1.335220 -1.410995  0.069466  1.672440 -1.680814 -1.598549  0.521277 -1.871883  ... -1.775825 -0.046493  0.723062  1.785805  1.166462  2.608919  1.078712  2.193650  1.377550  1.002753
13  1.436239  0.494849  1.781795  0.060173  0.538164  1.890070 -2.363284  2.231389 -1.082167  0.040986  ... -0.764243 -1.155260  0.084449  1.592648  0.105955  1.080390 -1.063937  0.691866 -0.906071  0.383779
14 -0.113100  0.519679  0.316672  0.299135  3.229518  1.496113 -0.325615  0.203938 -2.198124 -0.356190  ...  0.700703  0.913256 -0.329941 -0.149384  0.141958  2.597984  0.221110  1.489295  1.089976 -1.265493
15  0.301521  0.997564 -0.672755 -1.215677  0.949777  0.474997 -0.279164  1.144048 -1.059472  0.068650  ...  0.796498 -1.032138  0.977697  0.790623  0.725540  1.646803  1.253047  0.296801  0.798098  2.022164

[16 rows x 64 columns]
```

*Note: y embedding vector will be the same shape as our x.*

### Step 4: Transformer Block

#### 4.1 Multi-head Attention Overview

Let's bring back our Multi-head Attention diagram.

![Multi-head Attention|500](images/attention-block-step.png)

Now we have our input embedding **X**, we can start to implement the Multi-head Attention block. There will be a series of steps to implement the Multi-head Attention block. Let's code them one by one.

#### 4.2 Prepare Q,K,V

```python
# Prepare Query, Key, Value for Multi-head Attention

query = key = value = X # [4, 16, 64] [batch_size, context_length, d_model]

# Define Query, Key, Value weight matrices
Wq = nn.Linear(d_model, d_model)
Wk = nn.Linear(d_model, d_model)
Wv = nn.Linear(d_model, d_model)

Q = Wq(query) #[4, 16, 64]
Q = Q.view(batch_size, -1, num_heads, d_model // num_heads)  #[4, 16, 4, 16]

K = Wk(key) #[4, 16, 64]
K = K.view(batch_size, -1, num_heads, d_model // num_heads)  #[4, 16, 4, 16]

V = Wv(value) #[4, 16, 64]
V = V.view(batch_size, -1, num_heads, d_model // num_heads)  #[4, 16, 4, 16]
```

We then reshape our Q, K, V to [batch_size, num_heads, context_length, head_size] for further computation.

```python
# Transpose q,k,v from [batch_size, context_length, num_heads, head_size] to [batch_size, num_heads, context_length, head_size]
# The reason is that treat each batch with "num_heads" as its first dimension.
Q = Q.transpose(1, 2) # [4, 4, 16, 16]
K = K.transpose(1, 2) # [4, 4, 16, 16]
V = V.transpose(1, 2) # [4, 4, 16, 16]
```

#### 4.3 Calculate QK^T Attention

This can be done very easily by using the torch.matmul function.

```python
# Calculate the attention score betwee Q and K^T
attention_score = torch.matmul(Q, K.transpose(-2, -1))
```

#### 4.4 Scale

```python
# Then Scale the attention score by the square root of the head size
attention_score = attention_score / math.sqrt(d_model // num_heads)

```

We can actually rewrite 4.3 and 4.4 in one line:

```python
attention_score = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_model // num_heads) # [4, 4, 16, 16] #[4, 4, 16, 16] [batch_size, num_heads, context_length, context_length]
print(pd.DataFrame(attention_score[0][0].detach().cpu().numpy()))
```

Printed output *(one sequence of one batch)*:

```text
          0         1         2         3         4         5         6         7         8         9         10        11        12        13        14        15
0   0.105279 -0.365092 -0.339839 -0.650558 -0.464043 -0.531401  0.437939 -0.650732 -0.616331 -0.429000 -0.332607  0.080401  0.000111 -0.601670 -0.783942  0.147967
1  -0.302636  0.525435  0.863502 -0.218539  0.600691 -0.413970  0.408111  0.765074 -0.376257  0.233526  0.915393 -0.263153  0.683832  0.430964  0.802033  0.281169
2   0.201820  0.156336 -0.245585  0.101653  0.228243 -0.565197  0.589193 -0.579525 -0.080071  0.078848 -0.471447  0.481268 -0.129725 -0.123364 -0.963065 -0.582126
3   0.517998 -0.303064  0.484515 -0.399551 -0.004528 -0.028223 -0.602194  0.107085 -0.504462  0.017590  0.592893 -0.750240  0.022489 -0.014217 -0.038678  0.484633
4   0.519200  0.322036  0.328027 -0.031755  0.006269  0.133609 -0.095071 -0.252013  0.096449 -0.268063 -0.306129 -0.045432 -0.027766 -0.163095 -0.338737  0.712901
5  -0.635913  0.137114  0.083046  0.234778 -0.668992 -0.366838 -0.613126  0.245075 -0.042131  0.221872  0.806992 -0.279996  0.046113  0.646270  0.284564  0.478298
6  -0.287777 -0.841604 -0.128455 -0.566180  0.079559 -0.530863 -0.082675  0.072495 -0.264806 -0.229649  0.269325 -0.185602 -0.366693 -0.321176 -0.130587  0.416121
7  -0.798519 -0.905525  0.317880 -0.176577  0.751465 -0.564863  1.014724 -0.068284 -0.527703  0.118972  0.085287 -0.102589 -0.640548  0.376717 -0.120097  0.164074
8   0.141614 -0.022169  0.152088 -0.519404 -0.069152 -0.880496 -0.229767 -0.849347 -0.539544 -0.510258 -0.246146 -0.266640 -0.086958 -0.577571 -1.191547  0.050306
9  -0.097493  0.860376  0.073501  0.150553 -0.651579 -0.376676 -0.691368  0.315606  0.135982  0.292198  0.774460 -0.131879  0.626085  0.452120  0.153703  0.082386
10 -0.469827  0.302545 -0.015767 -0.175387 -0.049927 -0.706852  0.511237  0.043908 -0.492887 -0.168435 -0.167744  0.016956  0.141400 -0.102674 -0.072396 -0.261558
11 -0.335474 -0.399539 -0.093901 -0.682290  0.312682 -0.310319  0.344753  0.017465 -0.364808 -0.262316 -0.282589 -0.239767  0.008904 -0.621042 -0.261246 -0.214888
12 -1.757631 -0.967825 -0.516159 -0.246766 -0.352132 -0.780370 -0.262975 -0.793605 -0.238561 -0.374695 -0.132526 -0.126956 -0.524015 -0.194315 -1.046538 -0.402560
13  0.550975  0.313643 -0.074468  0.519995 -0.149188 -0.565922  0.199527 -0.738029  0.142203 -0.164007 -0.494203  0.570010 -0.579608 -0.198923 -0.869503 -0.120218
14 -0.616347 -0.812240  0.245260  0.167278  0.913596 -0.493119  1.139083 -0.300623 -0.399155  0.200648 -0.114634  0.147219 -0.829207  0.363519 -0.325846  0.026840
15 -0.145391  0.514632 -0.296119 -0.038103 -0.187110 -0.634636  0.509902 -0.338267 -0.231534 -0.007304 -0.432799  0.339123  0.248173 -0.242426 -0.595925 -0.442379
```

#### 4.5 Mask

```python
# Apply Mask to attention scores
attention_score = attention_score.masked_fill(torch.triu(torch.ones(attention_score.shape[-2:]), diagonal=1).bool(), float('-inf')) #[4, 4, 16, 16] [batch_size, num_heads, context_length, context_length]
print(pd.DataFrame(attention_score[0][0].detach().cpu().numpy()))
```

Printed output *(one sequence of one batch)*:

```text
         0         1         2         3         4         5         6         7         8         9         10        11        12        13        14        15
0   0.105279      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
1  -0.302636  0.525435      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
2   0.201820  0.156336 -0.245585      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
3   0.517998 -0.303064  0.484515 -0.399551      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
4   0.519200  0.322036  0.328027 -0.031755  0.006269      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
5  -0.635913  0.137114  0.083046  0.234778 -0.668992 -0.366838      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
6  -0.287777 -0.841604 -0.128455 -0.566180  0.079559 -0.530863 -0.082675      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
7  -0.798519 -0.905525  0.317880 -0.176577  0.751465 -0.564863  1.014724 -0.068284      -inf      -inf      -inf      -inf      -inf      -inf      -inf      -inf
8   0.141614 -0.022169  0.152088 -0.519404 -0.069152 -0.880496 -0.229767 -0.849347 -0.539544      -inf      -inf      -inf      -inf      -inf      -inf      -inf
9  -0.097493  0.860376  0.073501  0.150553 -0.651579 -0.376676 -0.691368  0.315606  0.135982  0.292198      -inf      -inf      -inf      -inf      -inf      -inf
10 -0.469827  0.302545 -0.015767 -0.175387 -0.049927 -0.706852  0.511237  0.043908 -0.492887 -0.168435 -0.167744      -inf      -inf      -inf      -inf      -inf
11 -0.335474 -0.399539 -0.093901 -0.682290  0.312682 -0.310319  0.344753  0.017465 -0.364808 -0.262316 -0.282589 -0.239767      -inf      -inf      -inf      -inf
12 -1.757631 -0.967825 -0.516159 -0.246766 -0.352132 -0.780370 -0.262975 -0.793605 -0.238561 -0.374695 -0.132526 -0.126956 -0.524015      -inf      -inf      -inf
13  0.550975  0.313643 -0.074468  0.519995 -0.149188 -0.565922  0.199527 -0.738029  0.142203 -0.164007 -0.494203  0.570010 -0.579608 -0.198923      -inf      -inf
14 -0.616347 -0.812240  0.245260  0.167278  0.913596 -0.493119  1.139083 -0.300623 -0.399155  0.200648 -0.114634  0.147219 -0.829207  0.363519 -0.325846      -inf
15 -0.145391  0.514632 -0.296119 -0.038103 -0.187110 -0.634636  0.509902 -0.338267 -0.231534 -0.007304 -0.432799  0.339123  0.248173 -0.242426 -0.595925 -0.442379
```

as we can see the diagonal and the upper triangle are masked with -inf.

#### 4.6 Softmax

```python
# Softmax the attention score
attention_score = torch.softmax(attention_score, dim=-1)  #[4, 4, 16, 16] [batch_size, num_heads, context_length, context_length]
print(pd.DataFrame(attention_score.detach().cpu().numpy()))
```

Printed output *(one sequence of one batch)*:

```text
          0         1         2         3         4         5         6         7         8         9         10        11        12        13        14        15
0   0.062604  0.062472  0.062478  0.062419  0.062452  0.062439  0.062748  0.062419  0.062424  0.062459  0.062479  0.062595  0.062568  0.062427  0.062399  0.062619
1   0.062377  0.062529  0.062643  0.062387  0.062551  0.062364  0.062499  0.062605  0.062368  0.062460  0.062664  0.062381  0.062577  0.062505  0.062619  0.062470
2   0.062565  0.062551  0.062453  0.062535  0.062574  0.062400  0.062717  0.062398  0.062488  0.062529  0.062414  0.062668  0.062477  0.062479  0.062354  0.062398
3   0.062647  0.062427  0.062634  0.062411  0.062486  0.062480  0.062384  0.062513  0.062396  0.062491  0.062679  0.062367  0.062492  0.062483  0.062478  0.062634
4   0.062635  0.062566  0.062567  0.062473  0.062481  0.062512  0.062460  0.062430  0.062502  0.062428  0.062421  0.062470  0.062474  0.062446  0.062416  0.062720
5   0.062371  0.062501  0.062488  0.062527  0.062367  0.062405  0.062373  0.062529  0.062461  0.062523  0.062744  0.062418  0.062480  0.062669  0.062541  0.062603
6   0.062467  0.062379  0.062504  0.062417  0.062562  0.062422  0.062516  0.062560  0.062472  0.062480  0.062628  0.062490  0.062451  0.062460  0.062503  0.062689
7   0.062358  0.062348  0.062566  0.062444  0.062742  0.062384  0.062900  0.062465  0.062389  0.062509  0.062500  0.062458  0.062375  0.062585  0.062455  0.062521
8   0.062632  0.062573  0.062636  0.062449  0.062559  0.062391  0.062513  0.062395  0.062445  0.062450  0.062509  0.062504  0.062553  0.062438  0.062356  0.062598
9   0.062434  0.062727  0.062467  0.062484  0.062360  0.062391  0.062356  0.062525  0.062480  0.062519  0.062687  0.062428  0.062625  0.062565  0.062484  0.062469
10  0.062419  0.062608  0.062511  0.062473  0.062502  0.062385  0.062693  0.062527  0.062415  0.062475  0.062475  0.062520  0.062555  0.062490  0.062497  0.062455
11  0.062463  0.062450  0.062519  0.062403  0.062655  0.062468  0.062669  0.062551  0.062457  0.062478  0.062474  0.062484  0.062548  0.062412  0.062479  0.062489
12  0.062327  0.062405  0.062489  0.062561  0.062530  0.062435  0.062556  0.062433  0.062564  0.062524  0.062599  0.062601  0.062487  0.062578  0.062394  0.062517
13  0.062685  0.062591  0.062482  0.062671  0.062466  0.062395  0.062554  0.062374  0.062538  0.062463  0.062405  0.062693  0.062393  0.062456  0.062360  0.062472
14  0.062372  0.062352  0.062530  0.062509  0.062806  0.062387  0.062958  0.062414  0.062400  0.062518  0.062447  0.062504  0.062350  0.062566  0.062410  0.062476
15  0.062479  0.062693  0.062448  0.062504  0.062470  0.062394  0.062691  0.062440  0.062460  0.062512  0.062424  0.062620  0.062588  0.062458  0.062399  0.062422
```

after applying the softmax function, the scores are now between 0 and 1, and the sum of each row is 1.

#### 4.7 Calculate V Attention

Finally, we multiply the attention scores against **V** to get the output of the Multi-head Attention block.

```python
# Calculate the V attention output
A = torch.matmul(attention_score, V) # [4, 4, 16, 16] [batch_size, num_heads, context_length, head_size]
print(attention_output.shape)
```

Printed output:

```text
torch.Size([4, 4, 16, 16])
```

*Note: the shape now is [4, 4, 16, 16] which is [batch_size, num_heads, context_length, head_size]*.

#### 4.8 Concatenate and Output

Recall from the [last article](#Transformer%20Architecture#4.8%20Concatenate%20and%20Output) we need to concatenate the output of the Multi-head Attention block and feed it into a linear layer.

```python
A = A.transpose(1, 2) # [4, 16, 4, 16] [batch_size, context_length, num_heads, head_size]
A = A.reshape(batch_size, -1, d_model) # [4, 16, 64] [batch_size, context_length, d_model]
```

*Note: the shape now is [4, 16, 64] which is [batch_size, context_length, d_model]*.

Now, we can apply another [64,64] linear layer of **Wo** *(which are learned weights during training)* and get our final output of the Multi-head Attention block:

```python
# Define the output weight matrix
Wo = nn.Linear(d_model, d_model)
output = Wo(A) # [4, 16, 64] [batch_size, context_length, d_model]

print(output.shape)
```

If we print it out, the shape is back to [4, 16, 64] which is same as our input embedding shape.

### Step 5: Residual Connection and Layer Normalization

Now we have the output of the Multi-head Attention block, we can apply the residual connection and layer normalization.

```python
# Add residual connection
output = output + X

# Add Layer Normalization
layer_norm = nn.LayerNorm(d_model)
output = layer_norm(output)
```

### Step 6: Feed Forward Network

```python
# Define Feed Forward Network
output = nn.Linear(d_model, d_model * 4)(output)
output = nn.ReLU()(output)
output = nn.Linear(d_model * 4, d_model)(output)
output = torch.dropout(output, p=dropout, train=True)
```

Add the last residual connection and layer normalization:

```python
# Add residual connection
output = output + X
# Add Layer Normalization
layer_norm = nn.LayerNorm(d_model)
output = layer_norm(output)
```

### Step 7: Repeat step 4 to 6

What we've finished above is just one transformer block. In practise, we will stack multiple transformer blocks together to form a transformer decoder.

We actually should pack our code to classes and use PyTorch nn.Module to build our transformer decoder. But for demonstration, we'll just leave it with one block.

### Step 8: Output Probabilities

Apply the final linear layer to get our logits:

```python
logits = nn.Linear(d_model, max_token_value)(output)
print(pd.DataFrame(logits[0].detach().cpu().numpy()))
```

The last step is to *softmax* the logits to get the probabilities of each token:

```python
# torch.softmax usually used during inference, during training we use torch.nn.CrossEntropyLoss
# but for illustration purpose, we'll use torch.softmax here
probabilities = torch.softmax(logits, dim=-1)
```

```text
      0         1         2         3         4         5         6         7         8         9       ...    100059    100060    100061    100062    100063    100064    100065    100066    100067    100068
0   0.000007  0.000008  0.000006  0.000005  0.000004  0.000004  0.000009  0.000007  0.000009  0.000008  ...  0.000013  0.000005  0.000006  0.000014  0.000009  0.000005  0.000005  0.000016  0.000006  0.000005
1   0.000018  0.000016  0.000006  0.000017  0.000005  0.000006  0.000005  0.000005  0.000008  0.000004  ...  0.000006  0.000004  0.000006  0.000007  0.000006  0.000007  0.000014  0.000020  0.000004  0.000001
2   0.000013  0.000007  0.000008  0.000003  0.000007  0.000009  0.000021  0.000005  0.000007  0.000013  ...  0.000018  0.000009  0.000010  0.000010  0.000018  0.000009  0.000007  0.000008  0.000005  0.000015
3   0.000005  0.000013  0.000011  0.000004  0.000006  0.000007  0.000012  0.000006  0.000015  0.000010  ...  0.000032  0.000006  0.000008  0.000005  0.000014  0.000009  0.000021  0.000014  0.000004  0.000005
4   0.000005  0.000010  0.000008  0.000006  0.000017  0.000005  0.000010  0.000003  0.000008  0.000010  ...  0.000012  0.000005  0.000010  0.000003  0.000015  0.000022  0.000015  0.000010  0.000013  0.000005
5   0.000008  0.000004  0.000007  0.000003  0.000004  0.000011  0.000018  0.000007  0.000002  0.000010  ...  0.000013  0.000004  0.000012  0.000010  0.000015  0.000017  0.000010  0.000019  0.000013  0.000012
6   0.000005  0.000008  0.000014  0.000004  0.000007  0.000007  0.000012  0.000016  0.000005  0.000005  ...  0.000012  0.000007  0.000012  0.000022  0.000011  0.000018  0.000011  0.000010  0.000004  0.000014
7   0.000004  0.000008  0.000003  0.000006  0.000005  0.000019  0.000010  0.000016  0.000007  0.000011  ...  0.000014  0.000007  0.000007  0.000010  0.000013  0.000012  0.000013  0.000003  0.000008  0.000004
8   0.000002  0.000006  0.000005  0.000004  0.000006  0.000010  0.000008  0.000006  0.000016  0.000012  ...  0.000022  0.000004  0.000006  0.000011  0.000031  0.000016  0.000022  0.000006  0.000006  0.000005
9   0.000006  0.000005  0.000010  0.000008  0.000019  0.000018  0.000012  0.000011  0.000005  0.000015  ...  0.000019  0.000008  0.000005  0.000029  0.000009  0.000010  0.000009  0.000017  0.000007  0.000007
10  0.000011  0.000005  0.000008  0.000007  0.000017  0.000009  0.000007  0.000013  0.000010  0.000008  ...  0.000015  0.000011  0.000012  0.000007  0.000012  0.000020  0.000010  0.000006  0.000011  0.000009
11  0.000011  0.000006  0.000004  0.000005  0.000006  0.000012  0.000009  0.000007  0.000007  0.000004  ...  0.000042  0.000011  0.000010  0.000010  0.000021  0.000009  0.000004  0.000021  0.000008  0.000014
12  0.000005  0.000010  0.000007  0.000009  0.000007  0.000023  0.000011  0.000005  0.000006  0.000006  ...  0.000015  0.000006  0.000009  0.000003  0.000019  0.000010  0.000009  0.000056  0.000017  0.000004
13  0.000004  0.000016  0.000010  0.000010  0.000026  0.000008  0.000009  0.000002  0.000008  0.000007  ...  0.000014  0.000006  0.000010  0.000010  0.000007  0.000012  0.000008  0.000009  0.000016  0.000006
14  0.000003  0.000008  0.000019  0.000007  0.000014  0.000004  0.000009  0.000009  0.000005  0.000004  ...  0.000014  0.000010  0.000010  0.000003  0.000007  0.000013  0.000013  0.000005  0.000013  0.000002
15  0.000005  0.000010  0.000008  0.000005  0.000011  0.000010  0.000009  0.000005  0.000004  0.000005  ...  0.000009  0.000007  0.000012  0.000006  0.000013  0.000013  0.000008  0.000014  0.000005  0.000005

[16 rows x 100069 columns]

```

*Note what we get here is a huge matrix with shape [16, 100069] which is the probabilities of each token in the whole vocabulary.*

### Full Working Code

In practise, multiple transformer blocks will be stacked together to perform one decoding transaction. And during training, the output token will be compared with the ground truth token to calculate the loss. Then repeat the process for our **max_iters** times defined in the hyper parameters.

I have a full working Transformer Decoder code in my [GitHub](https://github.com/waylandzhang/Transformer-from-scratch) you can check out.

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/let-s-code-llm.html) · [Contents](#Contents) · [Skip 4 placeholder pages → Input Embedding](#Input%20Embedding)

## Let's Train LLM

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/let-s-train-llm.html) · [Contents](#Contents)

## Let's Fine-tune LLM

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/let-s-fine-tune-llm.html) · [Contents](#Contents)

## Advanced Topics

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/advanced-topics.html) · [Contents](#Contents)

## Tokenization

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/tokenization.html) · [Contents](#Contents)

## Input Embedding

To be updated...

### Word Vector Embeddings

A conceptual understanding of word vector embeddings is pretty much fundamental to understanding natural language processing. In essence, a word vector embedding takes individual words and translates them into a vector which somehow represents its meaning.

The details can vary from implementation to implementation, but the end result can be thought of as a “space of words”, where the space obeys certain convenient relationships. Words are hard to do math on, but vectors which contain information about a word, and how they relate to other words, are significantly easier to do math on. This task of converting words to vectors is often referred to as an “embedding”.

The most common way to generate word vector embeddings is to use a neural network. The neural network is trained on a large corpus of text, and learns to predict the surrounding words of a given word. The weights of the neural network are then used as the word vector embeddings.

As the state of the art has progressed, word embeddings have maintained an important tool, with GloVe, Word2Vec, and FastText all being popular choices. Sub-word embeddings are generally much more powerful than full word embeddings.

The Landmark Paper, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) popularized the general concept of attention and was the conceptual precursor to the multi-headed self attention mechanisms used in transformers.

In other words, it decides which inputs are currently relevant, and which inputs are not currently relevant.

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/embedding-vector-db.html) · [Contents](#Contents) · [Skip 14 placeholder pages → Using RAG](#Using%20RAG)

## Positional Encoding

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/positional-encoding.html) · [Contents](#Contents)

## What is Tensors

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/tensors.html) · [Contents](#Contents)

## Dot Product

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/dot-product.html) · [Contents](#Contents)

## Multi-Head Attention

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/multi-head-attention.html) · [Contents](#Contents)

## Layer Normalization

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/layer-normalization.html) · [Contents](#Contents)

## Feed Forward

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/feed-forward-network-fnn.html) · [Contents](#Contents)

## Dropout

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/dropout.html) · [Contents](#Contents)

## Softmax

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/softmax.html) · [Contents](#Contents)

## Gradient Descent

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/gradient-descent.html) · [Contents](#Contents)

## Scaling Laws

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/scaling-laws.html) · [Contents](#Contents)

## General Techniques

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/general-techniques.html) · [Contents](#Contents)

## Using HuggingFace

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/using-huggingface.html) · [Contents](#Contents)

## Using OpenAI API

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/using-openai-api.html) · [Contents](#Contents)

## Using Langchain

To be updated...

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/using-langchain.html) · [Contents](#Contents)

## Using RAG

To be updated...

<https://bdtechtalks.com/2023/11/22/rag-chatgpt-llamaindex/>

<https://towardsdatascience.com/retrieval-augmented-generation-intuitively-and-exhaustively-explain-6a39d6fe6fc9>

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/using-rag.html) · [Contents](#Contents)

## Reference & Resources

Below are some incredible resources that I recommend to read or watch if you are interested in learning more about the topics that I covered.

Some of them are great blog posts or videos that I was taught during my time at learning. Some of them are great tools or libraries that I use in my daily work.

### Explanations & Guides

- [Transformer Model Explaination](https://www.youtube.com/watch?v=bCz4OMemCcA)  
  A great YouTube video clearly explains the concepts of the ***transformer*** architecture.
- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)  
  Andrej Karpathy's famous video tutorial on how to build a GPT model from scratch.
- [Visual Guide to Transformers](https://www.youtube.com/watch?v=mMa2PmYJlCo&t=17s)  
  Another video guide to Transformer model by Jay Alammar.
- [Transformers from Scratch](https://blog.matdmiller.com/posts/2023-06-10_transformers/notebook.html)  
  A clear and easy implementation of Andrej's video contents by Mat Miller.
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)  
  A great blog post that explains the Transformer model in detail.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)  
  An implementation by Harvard that explains the Transformer model in detail.
- [Transformers from Scratch](https://peterbloem.nl/blog/transformers)  
  Handwrite the Transformer model code based on paper [《Attention is all you need》](https://arxiv.org/abs/2005.14165).
- [LLM Visualization](https://bbycroft.net/llm)  
  A great visualization of how the LLM model orchestrates.
- [GPT — Intuitively and Exhaustively Explained](https://towardsdatascience.com/gpt-intuitively-and-exhaustively-explained-c70c38e87491)  
  Exploring the architecture of OpenAI’s Generative Pre-trained Transformers.
- [Solving Transformer by Hand](https://medium.com/@fareedkhandev/understanding-transformers-from-start-to-end-a-step-by-step-math-example-16d4e64e6eb1#3316)  
  A Step-by-Step Math Example

### Ecosystem

- [HuggingFace](https://huggingface.co/)  
  A platform for sharing opensource models and datasets.
- [Lightening AI](https://lightning.ai/)  
  A platform for building, training, and deploying AI models in the cloud.
- [HeyGene](https://heygene.ai/)  
  A platform for video creators to generate AI-powered videos.
- [ChromaDB](https://www.trychroma.com/)  
  A vector DB for similarity search.
- [MPS](https://developer.apple.com/metal/pytorch/)  
  A PyTorch extension for Metal Performance Shaders for MAC.

---

*Last modified: 22 February 2024* · [Original page](https://waylandzhang.github.io/en/references.html) · [Contents](#Contents)
