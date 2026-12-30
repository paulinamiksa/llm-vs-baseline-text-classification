# LLM vs classical baseline for banking text classification

Is a large language model worth using for a simple text classification task, compared with a classical machine learning baseline?

This project compares a TF-IDF + logistic regression model with an LLM (zero-shot and two prompt variants) on the same set of banking customer messages, measuring quality, reliability of the output format, speed, token usage and cost.

## Key results

| Method | Accuracy (95% CI) | Invalid answers | Avg time per text |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.94 | 0 | < 0.01 s |
| LLM zero-shot (`openai/gpt-oss-120b` via Groq, low reasoning effort) | 0.93 (0.886–0.958) | 0 | 0.52 s |

Both methods were evaluated on the same fixed sample of 200 test messages, so the results are paired. The two models disagree on only 20 messages (baseline right / LLM wrong: 11, LLM right / baseline wrong: 9). McNemar's exact test gives **p = 0.82**, so the difference is **not significant**.

The LLM run used 58,080 tokens in total (about 290 tokens per message: 185 input, 105 output including reasoning).

**In short:** on this task the LLM is as good as the baseline, but not better. Its real advantage is that it needs no labelled data (see the learning curve below).

## Data

- **Dataset:** [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI: short customer messages to a bank, each labelled with one of 77 intents.
- **Subset:** 10 intents that are easy to confuse with each other, to keep the task focused and the LLM prompt short (1,445 training and 400 test messages).
- **Train / test:** the baseline is trained on the training split; both methods are evaluated on the same fixed sample of 200 test messages (`data/test_sample_200.csv`, 20 per intent), never used for training.

## Methods

### 1. Baseline: TF-IDF + logistic regression

- Text is turned into TF-IDF features (words and word pairs, weighted by how specific they are to a message).
- A logistic regression classifier is trained on the training split with scikit-learn.
- Accuracy 0.932 and macro F1 0.933 on the full test set (400 messages); accuracy 0.94 on the 200-message sample.

### 2. LLM zero-shot classification

- Model: `openai/gpt-oss-120b`, called through the Groq API (free tier).
- The prompt lists the 10 category names and asks for exactly one category in JSON format: `{"label": "<category>"}`. No training examples are included (zero-shot).
- Settings: `temperature=0` for reproducible answers, JSON mode to enforce the output format, low reasoning effort to reduce tokens and latency.
- **Validation:** an answer that is not valid JSON or not one of the 10 categories is counted as `INVALID` and treated as an error, not skipped.
- For every message the label, response time and token usage are saved (`data/llm_zero_shot_results.csv`).

## How much labelled data does the baseline need?

The baseline used 1,445 labelled messages, while the zero-shot LLM used none. To make the comparison fairer, the baseline was retrained on only *n* examples per class (5 random draws per size) and evaluated on the full test set:

| Examples per class | 5 | 10 | 20 | 50 | 100 | all (82–187) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline accuracy (mean ± std) | 0.71 ± 0.03 | 0.80 ± 0.01 | 0.85 ± 0.01 | 0.91 ± 0.01 | 0.93 ± 0.01 | 0.93 |

The baseline reaches the LLM's level (0.93) only at around 100 labelled examples per class. (The curve uses the full 400-message test set and the LLM the 200-message sample, so this comparison is indicative.)

## Findings

- **No quality gain from the LLM when labelled data is available.** The zero-shot LLM matched, but did not beat, the baseline. The baseline is also much faster, deterministic, runs locally and is fully explainable.
- **The LLM's advantage is data, not accuracy.** With few labelled examples (5–20 per class) the baseline is far worse than the zero-shot LLM.
- **The LLM's errors are systematic, not random.** 9 of its 14 errors confuse two similar intents:
  - `balance_not_updated_after_bank_transfer`: money has not appeared in the customer's own account;
  - `transfer_not_received_by_recipient`: the person the customer paid has not received the money.

  With only the label names in the prompt, the model cannot see the subtle difference that the baseline learned from labelled examples. Some messages, such as "My transfer is pending", are genuinely ambiguous.
- **The output format was reliable.** JSON mode plus validation gave 0 invalid answers out of 200.
- **Cost is not the main argument.** At about 290 tokens per message, 1 million messages a month would cost roughly $136 at the listed Groq price. The stronger arguments for the baseline are latency, determinism, no external dependency and no customer data leaving the company.
- **Takeaway:** for a narrow task with enough labelled data, a classical model is a strong and cheap default. An LLM becomes more attractive when labelled data is scarce, categories change often, or the task needs language understanding beyond keywords. Either way, it should be compared against a baseline on the same held-out data before it is used.

## Prompt experiments

I tested two prompt changes against the zero-shot prompt, each on the same 200 test messages:

- **Category descriptions:** a one-sentence description of every category, written from the label definitions. For the two transfer intents the description states the direction of the money (TO vs FROM the customer).
- **Few-shot:** 2 randomly sampled training messages per category (20 examples) added to the prompt. A check confirms that none of them appears in the test sample.

| Variant | Accuracy (95% CI) | Errors | Transfer-pair errors | Invalid | Avg tokens per text | Avg time per text |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.930 (0.886–0.958) | 14 | 9 | 0 | 290 | 0.52 s |
| With category descriptions | 0.935 (0.892–0.962) | 13 | 5 | 0 | 455 | 0.87 s |
| Few-shot (2 examples per class) | 0.925 (0.880–0.954) | 15 | 8 | 1 | 759 | 0.40 s |

- **Descriptions almost halved the targeted confusion** (9 → 5 errors), but fixed 4 messages and broke 3 others, so overall accuracy barely moved (McNemar p = 1.0).
- **Few-shot did not help:** it fixed 3 messages and broke 4 (McNemar p = 1.0), the transfer-pair confusion stayed and it produced the first invalid answer. Random examples do not target the categories the model actually confuses.
- **"Are you able to locate my card?"** was labelled `card_arrival` by both variants: the message itself is ambiguous, not the prompt.
- **Cost:** descriptions add 57% tokens per message, few-shot 162%. The lower few-shot latency comes from a run on a different day and reflects API load, not the prompt.
- **None of the differences is statistically significant.** On 200 messages the 95% confidence interval is roughly ±3–4 percentage points, so a change of one or two predictions is within noise.

**Takeaway:** a prompt change aimed at one error type can shift errors to other classes, and more context (more tokens) does not guarantee better answers. Evaluating only the problem being fixed would have overstated the improvement, which is why every variant is measured on the full test sample against the same baseline.

**Caveat:** the descriptions were designed after looking at the zero-shot errors on this test sample (a form of data leakage), so their result is likely optimistic and should be confirmed on fresh messages.

## Work in progress: fresh sample and hybrid approach (notebook 04)

Two open questions from the experiments above:

1. **Hybrid approach:** the baseline classifies every message, and only messages where its confidence (highest class probability) is below a threshold are sent to the LLM.
2. **Fresh sample:** do the results hold on the other 200 test messages of the same 10 intents (sample 2), which were not used for any design decision?

To keep the evaluation honest, the threshold is **chosen on sample 1** and **tested on sample 2**.

**Sample 1 (threshold selection, no new API calls):**

| Threshold | Share of messages sent to the LLM | Accuracy |
| --- | --- | --- |
| 0 (baseline only) | 0% | 0.940 |
| 0.2 | 2% | 0.955 |
| **0.3 (chosen)** | **13%** | **0.970** |
| 0.4 | 26% | 0.970 |
| 0.5 | 42% | 0.965 |
| 0.7 | 69% | 0.935 |
| 1.01 (LLM only) | 100% | 0.930 |

All 12 baseline errors on sample 1 have confidence below 0.5 (median 0.27, vs 0.58 for correct answers), so low confidence is a good signal of likely errors. A threshold of 0.3 is the lowest one that reaches the best accuracy while sending only 13% of messages to the LLM. Because it was chosen on sample 1, the 0.970 there is optimistic; sample 2 gives the honest estimate.

![Hybrid approach: accuracy vs share of messages sent to the LLM](figures/hybrid_curve.png)

**Cost:** at the listed Groq price, sending every message to the LLM costs about $136 per 1 million messages. The hybrid with threshold 0.3 sends only 13% of them, so it costs about **$18** – while being more accurate than either model alone on sample 1.

**Sample 2:** the API runs are in progress (the free tier allows 100 requests per day, so 400 calls take about 5 days; see "How to run"). Results will be added here.

## Code and tests

The prompt building, the API call and the validation of the answers are also available as a small module, `src/classify.py`. Unit tests in `tests/` (run with `pytest`) check, for example, that an answer outside the allowed categories or broken JSON is counted as `INVALID`, and that the prompt contains every category. The Groq client is replaced by a fake object, so the tests never call the API. GitHub Actions runs the tests on every push.

## Limitations

- Small test sample (200 messages), so only large differences are conclusive.
- 10 of the 77 intents, English only.
- One LLM; results may differ with other models.
- Prompt variants were designed after error analysis on the same sample (see caveat above).
- The free-tier API and its prices may change over time.

## Next steps

- **In progress (notebook 04):** confirm the results on the other 200 test messages of the same 10 intents, and test a hybrid approach (see below).
- Few-shot with targeted examples for the two confused transfer categories instead of random ones.
- Compare a smaller model (`openai/gpt-oss-20b`) and a model running locally.

## Project structure

```
├── data/
│   ├── test_sample_200.csv               # fixed evaluation sample
│   ├── baseline_sample_predictions.csv   # baseline predictions on the sample (for McNemar)
│   ├── llm_zero_shot_results.csv         # zero-shot LLM predictions, latency and tokens
│   ├── llm_descriptions_results.csv      # prompt with category descriptions
│   ├── llm_few_shot_results.csv          # prompt with 2 examples per category
│   ├── s2_llm_zero_shot_results.csv      # sample 2: zero-shot (filled over several days)
│   └── s2_llm_descriptions_results.csv   # sample 2: descriptions prompt (filled over several days)
├── figures/
│   └── hybrid_curve.png                  # accuracy vs share of messages sent to the LLM
├── notebooks/
│   ├── 01_baseline.ipynb                 # TF-IDF + logistic regression, learning curve
│   ├── 02_llm_zero_shot.ipynb            # zero-shot LLM, evaluation, McNemar, cost at scale
│   ├── 03_prompt_variants.ipynb          # prompt experiments and comparison
│   └── 04_fresh_sample_and_hybrid.ipynb  # hybrid approach and confirmation on a fresh sample
├── src/
│   └── classify.py                       # prompt, API call and answer validation
├── tests/
│   └── test_classify.py                  # unit tests with a fake API client (pytest)
├── .github/workflows/tests.yml           # runs the tests on every push
├── pytest.ini
├── requirements.txt
└── README.md
```

## How to run

1. Create and activate a virtual environment, then install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # on macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Create a free API key at [console.groq.com](https://console.groq.com) and put it in a `.env` file in the project root (this file is excluded from Git):
   ```
   GROQ_API_KEY=your_key_here
   ```
3. Run the notebooks in order: `01_baseline.ipynb`, `02_llm_zero_shot.ipynb`, then `03_prompt_variants.ipynb`. The API calls are commented out because their results are already saved in `data/`; uncomment them to call the API again.
4. `04_fresh_sample_and_hybrid.ipynb` respects the Groq free-tier limits (10 requests per minute, 100 per day per model):
   - open the same notebook once a day and click **Run All**; nothing needs to change between days;
   - each run makes up to 95 API calls (about 12 minutes) and appends every answer to `data/s2_llm_*_results.csv` straight away;
   - the next run skips messages that are already saved, so a stopped run (e.g. error 429) simply continues the next day;
   - after about 5 days both files have 200 rows and the results section shows the final comparison.

## Tools

Python, pandas, scikit-learn, SciPy, matplotlib, Jupyter, Groq API, pytest, GitHub Actions, Git.
