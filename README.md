# Kaggle Cats vs Dogs Redux: 10 Year Anniversary Edition

Kaggle's [Dogs vs. Cats Redux](https://www.kaggle.com/c/dogs-vs-cats-redux-kernels-edition) opened in 2016. I entered in February 2017, three days before it closed: I retrained the last layer of [Inception V3](https://arxiv.org/abs/1512.00567) with [TensorFlow 1.0](https://github.com/tensorflow/tensorflow/releases/tag/v1.0.0), wrote the preprocessing and the submission in Go, and scored 0.04851, top 4% of 1,315 teams. That code is on the [`legacy`](https://github.com/mauri870/kaggle-cats-vs-dogs-redux/tree/legacy) branch.

Ten years have passed since then, and I was curious what we could achieve with modern AI models, so I decided to run the competition again as an anniversary edition.

In 2017, the state of the art was fine-tuning an existing deep network, like Inception, ResNet or VGG. An ensemble of several of them would give you a better score, at the cost of weeks of GPU time. Today the pretrained models are so good that a simple classifier on top gets almost every photo right, and most of the ones it misses have bad labels. So nothing is fine-tuned. Each photo goes through two open pretrained models, Google's [SigLIP 2 So400m](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384) and Meta's [Perception Encoder](https://huggingface.co/timm/PE-Core-bigG-14-448), and a logistic regression on their outputs decides cat or dog. I wanted the strongest image models of 2026 that are free to use. Google's SigLIP 2 and Meta's Perception Encoder performed well. SigLIP 2 comes in four sizes, so I could test whether more parameters help. Turns out the 428M So400m is good enough for this task.

| | February 2017 | December 2026 |
|---|---|---|
| Model | Google [Inception V3](https://arxiv.org/abs/1512.00567), transfer learning | [SigLIP 2 So400m](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384) and [Perception Encoder bigG](https://huggingface.co/timm/PE-Core-bigG-14-448), transfer learning |
| Kaggle log loss, public and private | 0.04851 | **0.04181** |
| Place among 1,315 teams | 51st, top 4% | **20th, top 1.5%** |
| Accuracy without using the 25,000 labels | not possible | 99.87% |

**Only 20th place, were you expecting better 10 years later, huh?**

Well, Kaggle grades against its own test labels, and dozens of them name the wrong animal or a photo with no animal at all (see [Data quality](#data-quality)). A model that is sure and right is punished hard on every one of those.

The 2017 entries above it were less sure, so the broken labels cost them less. The top places were ensembles of several networks. The winner scored 0.03302.

After fixing the bad training labels (see [Data quality](#data-quality)), the model gets every remaining training photo right, with a log loss of 0.000001. That would very likely be 1st place.

I also tested it on the 7,349 photos of the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/). Trained only on the 25,000 Kaggle photos, it gets every one right, with a log loss of 0.00100 so the model generalizes well.

## The model

```
                         photo (any size)
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
     resize 384×384, normalise      resize 448×448, normalise
                 │                             │
                 ▼                             ▼
   ┌──────────────────────────┐  ┌──────────────────────────┐
   │ SigLIP 2 So400m          │  │ Perception Encoder bigG  │
   │ image tower, 428M params │  │ image tower, 1.88B params│
   │ (Google)  FROZEN         │  │ (Meta)    FROZEN         │
   └────────────┬─────────────┘  └────────────┬─────────────┘
                ▼                             ▼
        1,152 numbers                  1,280 numbers
        scaled to length 1             scaled to length 1
                └──────────────┬──────────────┘
                               ▼
                 side by side: 2,432 numbers
                               ▼
          ┌──────────────────────────────────────────┐
          │ logistic regression       TRAINED        │
          │ 2,432 weights + 1 bias, C = 1.0          │
          └────────────────────┬─────────────────────┘
                               ▼
                 score ÷ temperature (0.64)
                               ▼
                            sigmoid
                               ▼
                      P(dog), from 0 to 1
```

Like the 2017 entry, the new submission is built on transfer learning. The two pretrained models are used as released: each turns a photo into a list of numbers that describes it. Both lists go into a logistic regression, and that is the only part trained on the 25,000 labelled photos, just as only the last layer of Inception V3 was trained in 2017.

The last step is a logistic regression because it is trained on log loss, the same measure Kaggle scores, and because on frozen models like these, more complex classifiers do not do better ([Bensaid et al., 2026](https://arxiv.org/abs/2611.32672)).

Two models do better than one because they come from different labs, trained on different data, and they make different mistakes. On the corrected training labels, SigLIP 2 So400m alone gets 7 photos wrong, Perception Encoder alone gets 1 wrong, and together they get none wrong.

The temperature rescales how confident the regression is, and both it and C are chosen by cross-validation on the training photos. It matters for a single model: Perception Encoder alone scores 0.00609 without it and 0.00357 with it. For the final pair it changes almost nothing. For scoring, the regression is trained five times, each time on four fifths of the photos and tested on the rest; for the submission it is trained once on all 25,000.

## What else we learned

- **The pretrained models are good before any training.** Perception Encoder can also compare a photo with the sentences "a photo of a cat." and "a photo of a dog.". Doing only that, without learning from any of the 25,000 labels, it gets 99.87% of the training photos right.
- **Bigger models did not help.** SigLIP 2 comes in four sizes. The largest, with 1.16B parameters, was no better than the 428M So400m, alone or together with Perception Encoder. A submission using the largest scored 0.04145 on Kaggle, the same 20th place.
- **Caveat.** The Kaggle photos have been public since 2013, so some may have been part of the data these models were pretrained on.

## Data quality

The model gets 25 training photos wrong, and these 25 photos are 80% of the training loss: 6 are labelled as the wrong animal, 10 show a cat and a dog together, and 9 show no animal at all. The labels come from 2007 pet adoption listings.

Under each photo: its label in the dataset, and P(dog), the model's probability that it is a dog.

<img src="docs/audit.jpg" alt="The 25 training photos the model gets wrong, grouped by tag" width="100%">

## Running it

Download `train.zip` and `test.zip` from the [competition's data page](https://www.kaggle.com/c/dogs-vs-cats-redux-kernels-edition/data), then:

```bash
unzip -q train.zip -d data && unzip -q test.zip -d data
uv sync --group rocm   # or cu130 for NVIDIA, cpu for no GPU

uv run --group rocm python embed.py siglip2-so400m
uv run --group rocm python embed.py pe-core

uv run --group rocm python probe.py siglip2-so400m+pe-core
uv run --group rocm python probe.py siglip2-so400m+pe-core --clean results/fixes.csv --audit results/audit-clean.csv \
  --out results/probe-clean.json --submission submission-clean.csv
```

Tests: `uv run --group cpu pytest` and `uv run --only-dev ruff check`.
