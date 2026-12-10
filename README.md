# Music-Genre-Identifier

Predicting a song's genre from its lyrics alone, and analysing the sentiment and emotions of those lyrics.

The data comes from the Kaggle competition [Music Genre](https://www.kaggle.com/competitions/music-genre/data): about 134k labelled songs (after removing duplicates) with lyrics, year and view counts, in six genres (`country`, `misc`, `pop`, `rap`, `rb`, `rock`). The classes are heavily imbalanced: pop alone is about 41% of the songs and country under 3%. Because of that, **macro F1** (every genre counts equally) is the main metric throughout, and it is also the competition metric.

## Approaches and Results

Three genre classifiers were built, ranging from count-based embeddings to a fine-tuned transformer. All of them are scored on the same validation songs (a 25% split by song id, stratified by genre), so their results can be compared directly.

| Approach | Notebook | Val accuracy | Val macro F1 |
|---|---|---|---|
| Always predict the largest genre (pop) | | 0.41 | |
| Word2Vec (Skip-gram, 300d) song vectors + dense neural network | [word2vec_nn.ipynb](word2vec_nn.ipynb) | 0.482 | 0.424 |
| Own GloVe (25d) + TF-IDF + histogram gradient boosting, tuned with Hyperband | [classic_ML.ipynb](classic_ML.ipynb) | 0.601 | 0.490 |
| Fine-tuned `distilroberta-base` | [transformers.ipynb](transformers.ipynb), [transformer_evaluation.ipynb](transformer_evaluation.ipynb) | 0.631 | 0.590 |

Summary of the findings:

- **Word2Vec.** Averaging word vectors throws away most of what distinguishes a song. A dense network is only about one point better than a logistic regression on similar vectors, and a CNN + BiGRU over the word sequence did not help either (0.413), so the embeddings are the limit, not the classifier.
- **Classic ML.** The tree ensembles clearly beat naive Bayes and logistic regression. Adding 1000 TF-IDF columns to the GloVe vectors gave gradient boosting about 5.5 points of macro F1, and Hyperband tuning another 3.2. One-vs-rest and classifier-chain variants of the random forest raised accuracy but almost gave up on the small genres.
- **Transformer.** Reading the lyrics in context with light cleaning only (stopwords, punctuation and casing kept) gives the best results by a wide margin. The training uses a class-weighted loss, removes repeated lines, and truncates long songs to head + tail (Sun et al., 2019).

## Sentiment Analysis

[sentiment_analysis.ipynb](sentiment_analysis.ipynb) scores every song with three tools, VADER (per line), TextBlob and the emotion model `j-hartmann/emotion-english-distilroberta-base`, and asks four questions:

1. **Which sentiments and emotions dominate each genre?** Rap is clearly the angriest genre, country the saddest and rock the most fearful. R&B and country are the most positive genres, rap and rock the most negative.
2. **Do they change over the years?** Lyrics became less positive in every genre since the 1960s/70s. Rock and pop became more fearful and rap became sadder. All of these trends are weak.
3. **Does sentiment relate to popularity?** Hardly. The strongest signal is that more viewed rap songs are angrier and less sad.
4. **Do the tools agree?** Only moderately. The lexicon tools miss sadness, so a sad love song full of words like *love* and *miss* can come out positive.

The notebook ends with the limitations of the analysis. The most important one is that none of the scores were checked against human-labelled lyrics.

## Repository Structure

```
preprocessing_unified.ipynb   Download, cleaning, train/val split, and features for every model
classic_ML.ipynb              GloVe + TF-IDF features with random forest, gradient boosting, etc.
word2vec_tuning.ipynb         Word2Vec parameter selection (optional, result is hardcoded in word2vec_nn)
word2vec_nn.ipynb             Word2Vec song vectors + Keras network tuned with Hyperband
transformers.ipynb            Fine-tuning distilroberta-base for genre classification
transformer_evaluation.ipynb  Metrics, confusion matrix, confident mistakes, Kaggle submission
sentiment_analysis.ipynb      VADER, TextBlob and emotion analysis per genre, year and popularity

utils/
  pipeline_v3.py              Lyrics cleaning and tokenization (main_pipeline)
  GloVe.py                    PyTorch implementation of GloVe (Pennington et al., 2014)
  long_lyrics.py              Handling of songs over the 512-token transformer limit
  funcs.py                    Co-occurrence matrix, song vectors, diagnose/compare plots, Hyperband
```

The `data/` and `models/` folders are not tracked by git. `data/` holds the downloaded and preprocessed data, `models/` the trained models, checkpoints and results of the notebooks (`models/classic/`, `models/glove/`, `models/transformers/`, `models/word2vec/`). Running the notebooks recreates them.

## Setup

The project was developed in a conda environment:

```bash
conda create -n text-mining python
conda activate text-mining
pip install -r requirements.txt
```

Keras runs on the PyTorch backend, so TensorFlow is not needed.

**Kaggle access.** `preprocessing_unified.ipynb` downloads the data with the Kaggle API. This needs an API token (`kaggle auth login`, or a token from *Kaggle → Settings → API*), and you must have accepted the competition rules on the competition page. An old `~/.kaggle/kaggle.json` takes precedence over a `kaggle auth login` session. If that key has expired, the download fails with `401 Unauthorized`; rename or remove the file to fix it.

## Running the Notebooks

1. **Run [preprocessing_unified.ipynb](preprocessing_unified.ipynb) first.** It downloads the data and writes everything the other notebooks read:

   | Output | Used by |
   |---|---|
   | `data/splits.parquet`, `data/validation_ids.parquet` | all models (the shared train/validation split) |
   | `data/data-w2v/` (tokenized lyrics) | Word2Vec notebooks |
   | `data/data-GloVe/`, `data/data-Classic/` (GloVe and TF-IDF features) | `classic_ML.ipynb` |
   | `data/data-transformers/` (lightly cleaned lyrics) | transformer notebooks, `sentiment_analysis.ipynb` |

2. **Then run any of the branches**, in any order:
   - `classic_ML.ipynb`
   - `word2vec_nn.ipynb` (and optionally `word2vec_tuning.ipynb` before it, which takes about 35 minutes per run)
   - `transformers.ipynb`, then `transformer_evaluation.ipynb`. A GPU is strongly recommended; the model was fine-tuned on Google Colab. The notebook saves a checkpoint after every epoch, so a disconnected session resumes where it stopped.
   - `sentiment_analysis.ipynb`

Several notebooks have a `TRAIN` switch at the top. Set it to `False` to load saved results instead of training again.

Each classifier notebook ends by writing a Kaggle submission file (`id,tag`). Before saving, the file is checked against `data/sample_submission.csv`.
