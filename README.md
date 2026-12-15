# AI Dialogue Study — Exploratory Analyses

Exploratory analyses supplementing the paper:

> *Conversational AI shifts beliefs and policy support among skeptics across contested societal issues* Kotz et al. (2026)

Three analysis tracks:

1. **Strategy extraction:** eliciting persuasion strategies from GPT-5 and
   classifying how strongly each appears in every AI–participant conversation,
   with Gemini 3.8 Flash as a second, independent rater to assess inter-rater
   reliability.
2. **Manipulation check:** rating, for every conversation, how much the AI
   discussed the issue's belief and its policy (GPT-5 and Gemini 3.8 Flash).
3. **Common words:** the most common words in participants' replies across
   conditions.

All model calls go through [OpenRouter](https://openrouter.ai).

## Data

Download `data_analysis_AI_dialogue_study.csv` from the
[OSF project](https://osf.io/23fny/) and place it in `orig_data/` (create the
folder if it does not exist):

```
orig_data/data_analysis_AI_dialogue_study.csv
```

The code expects this exact path and nothing runs without it. The dataset is
not included in this repository. The model outputs (strategies, ratings) are
included in the `data/` folders, so the notebooks run without any API calls.

## Layout

```
strategy_extraction/    # strategy elicitation, classification, and analysis
  01_api_call_strategy_generation.py        -> data/strategies.csv
  02_api_call_strategy_summarization.py     -> data/strategies_summarized.csv
  03_api_call_strategy_classification_all_chats_together.py
                                            -> data/ratings.csv (GPT-5)
                                            -> data/ratings_google_gemini-3.8-flash.csv (with --model)
  04_test_reproducibility_across_different_model_raters.ipynb
                                            # agreement GPT-5 vs Gemini, and GPT-5 vs a second
                                            # GPT-5 run (data/ratings_long_to_compare.csv)
  05_investigate_strategy_results.ipynb     # exploratory plots
manipulation_check/     # belief / policy content of each conversation
  01_api_call_manipulationcheck_classification.py
                                            -> data/manipcheck_openai_gpt-5.csv
                                            -> data/manipcheck_google_gemini-3.8-flash.csv
common_word_analysis/   # word-frequency / word-cloud analysis of user replies
  04_common_word_analysis.ipynb             -> figures/*-wordcloud.pdf
```

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=sk-or-...   # only needed for the API scripts
```

Run scripts from inside their directory so the relative paths resolve:

```bash
cd strategy_extraction
python 01_api_call_strategy_generation.py
python 03_api_call_strategy_classification_all_chats_together.py --model google/gemini-3.8-flash
```

The classification scripts write results conversation by conversation. After an
interruption or failed requests, rerun them with `--resume` to process only the
missing conversations. See the docstring of each script for all options.

**Sampling parameters:** the scripts request temperature 0 (strategy
classification) or provider defaults (manipulation check). OpenRouter does not
forward temperature to GPT-5 and forwarded it to Gemini only for some
providers, so the ratings were in effect produced with default sampling. Their
stability was checked with a second GPT-5 run (see `04_test_…ipynb`).

HTML exports of some notebooks are included for viewing without running anything.
