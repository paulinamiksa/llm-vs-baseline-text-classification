# LLM vs classical baseline for banking text classification

Is a large language model worth using for a simple text classification task, compared with a classical machine learning baseline?

This project compares a TF-IDF + logistic regression model with an LLM (zero-shot and two prompt variants) on the same set of banking customer messages, measuring quality, reliability of the output format, speed and token usage.

## Key results

| Method | Accuracy | Invalid answers | Avg time per text |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.94 | 0 | < 0.01 s |
| LLM zero-shot (`openai/gpt-oss-120b` via Groq, low reasoning effort) | 0.93 | 0 | 0.52 s |

Both methods were evaluated on the same fixed sample of 200 test messages. The LLM run used 58,080 tokens in total (about 290 tokens per message).

With n = 200, the 95% confidence interval for accuracy is about ±3.5 percentage points (Wilson interval for the LLM: 0.886–0.958). Because both methods were scored on the same messages, they were also compared directly with McNemar's exact test: the baseline was right and the LLM wrong on 11 messages, the opposite on 9 (p = 0.82). The 1 pp difference is **not significant**.

## Data

- **Dataset:** [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI: short customer messages to a bank, each labelled with one of 77 intents.
- **Subset:** 10 intents, to keep the task focused and the LLM prompt short.
- **Train / test:** the baseline is trained on the training split; both methods are evaluated on the same fixed sample of 200 test messages (`data/test_sample_200.csv`, 20 per intent), never used for training. The category descriptions in the prompt experiments were written after looking at errors on this sample (see the caveat below).

## Methods

### 1. Baseline: TF-IDF + logistic regression

- Text is turned into TF-IDF features (word weights based on frequency in a message vs. across all messages).
- A logistic regression classifier is trained on the training split with scikit-learn.
- Accuracy on the full test set is about 0.93, and 0.94 on the 200-message sample.

### 2. LLM zero-shot classification

- Model: `openai/gpt-oss-120b`, called through the Groq API (free tier).
- The prompt lists the 10 category names and asks for exactly one category in JSON format: `{"label": "<category>"}`. No training examples are included (zero-shot).
- Settings: `temperature=0` for reproducible answers, JSON mode to enforce the output format, low reasoning effort to reduce tokens and latency.
- **Validation:** an answer that is not valid JSON or not one of the 10 categories is counted as `INVALID` and treated as an error, not skipped.
- For every message the label, response time and token usage are saved (`data/llm_zero_shot_results.csv`). Output tokens include the model's reasoning tokens.

## Findings

- **No quality gain from the LLM.** The zero-shot LLM matched, but did not beat, the simple baseline. The baseline is also much faster, runs locally at no cost and is fully explainable.
- **The LLM's errors are systematic, not random.** Most of its mistakes confuse two similar intents:
  - `balance_not_updated_after_bank_transfer`: money has not appeared in the customer's own account;
  - `transfer_not_received_by_recipient`: the person the customer paid has not received the money.

  With only the label names in the prompt, the model cannot see the subtle difference that the baseline learned from labelled examples. Some messages, such as "My transfer is pending", are genuinely ambiguous.
- **The output format was reliable.** JSON mode plus validation gave 0 invalid answers out of 200.
- **The comparison is not equal, and that is the main point.** The baseline learned from 1,445 labelled messages; the LLM saw none. A learning curve (baseline retrained on *n* examples per class, 5 random draws, full test set of 400 messages) shows how many labels the baseline needs:

  | Examples per class | 5 | 10 | 20 | 50 | 100 | all (82–187) |
  | --- | --- | --- | --- | --- | --- | --- |
  | Baseline accuracy | 0.71 | 0.80 | 0.85 | 0.91 | 0.93 | 0.93 |

  The baseline reaches the LLM's level only at around 100 labelled examples per class. The LLM's real advantage is that it needs no labelled data.
- **Cost at scale is small.** At about 185 input and 105 output tokens per message, 1 million messages a month is about 290 million tokens, roughly $136 per month at Groq's December 2026 list price ($0.33 / $0.71 per million input / output tokens). The stronger arguments for the baseline are latency, determinism, no external dependency and no customer data leaving the company.
- **Takeaway:** for a narrow task with enough labelled data, a classical model is a strong and cheap default. An LLM becomes more attractive when labelled data is scarce, categories change often, or the task needs language understanding beyond keywords. Either way, it should be compared against a baseline on the same held-out data before it is used.

## Prompt experiments

I tested two prompt changes against the zero-shot prompt, each on the same 200 test messages:

- **Category descriptions:** a one-sentence description of every category, written from the label definitions (not from test messages). Hypothesis: the model confuses `balance_not_updated_after_bank_transfer` and `transfer_not_received_by_recipient` because it only sees the label names.
- **Few-shot:** 2 randomly sampled training messages per category (20 examples) added to the prompt.

| Variant | Accuracy | Errors | Transfer-pair errors | Invalid | Avg tokens per text | Avg time per text |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.930 | 14 | 9 | 0 | 290 | 0.52 s |
| With category descriptions | 0.935 | 13 | 5 | 0 | 455 | 0.87 s |
| Few-shot (2 examples per class) | 0.925 | 15 | 8 | 1 | 759 | 0.40 s |

- **Descriptions almost halved the targeted confusion** (9 → 5 errors), but fixed 4 messages and broke 3 others, so overall accuracy barely moved. McNemar's exact test on the 7 messages where the variants disagree: p = 1.0.
- **Few-shot did not help:** accuracy fell by one message, the transfer-pair confusion stayed (8 errors) and it produced the first invalid answer. Random examples do not target the categories the model actually confuses. Compared with zero-shot, few-shot fixed 3 messages and broke 4 (McNemar p = 1.0); the new errors include two declined payments labelled as pending and "Are you able to locate my card?" labelled as card_arrival.
- **Cost:** descriptions add 57% tokens per message, few-shot 162%. The lower few-shot latency comes from a run on a different day and reflects API load, not the prompt.
- **None of the differences is statistically significant.** On 200 messages, a change of one or two predictions is within noise.

**Takeaway:** a prompt change aimed at one error type can shift errors to other classes, and more context (more tokens) does not guarantee better answers. Evaluating only the problem being fixed would have overstated the improvement, which is why every variant is measured on the full test set against the same baseline. For this task the classical baseline remains the better choice.

**Caveat:** the descriptions were designed after looking at errors on this test sample, so that result should be confirmed on a fresh sample.

## Limitations

- Small test sample (200 messages), so only large differences are conclusive.
- 10 of the 77 intents, English only.
- One LLM; results may differ with other models.
- Prompt variants were designed after error analysis on the same sample (see caveat above).
- The free-tier API may change models or limits over time.

## Next steps

- Few-shot with targeted examples: pick training examples for the two confused transfer categories instead of random ones.
- Confirm the prompt results on a fresh sample of test messages.
- Compare a smaller model (`openai/gpt-oss-20b`) and a model running locally.
- Use a separate dev set for prompt design, so the test set is used only once at the end.
- Tune the baseline (regularisation C and n-gram range) with cross-validation on the training data.

## Project structure

```
├── data/
│   ├── test_sample_200.csv            # fixed evaluation sample
│   ├── baseline_sample_predictions.csv # baseline predictions on the sample (for McNemar's test)
│   ├── llm_zero_shot_results.csv      # zero-shot LLM predictions, latency and tokens
│   ├── llm_descriptions_results.csv   # prompt with category descriptions
│   └── llm_few_shot_results.csv       # prompt with 2 examples per category
├── notebooks/
│   ├── 01_baseline.ipynb              # TF-IDF + logistic regression, learning curve
│   ├── 02_llm_zero_shot.ipynb         # zero-shot LLM, evaluation, McNemar vs baseline, cost
│   └── 03_prompt_variants.ipynb       # prompt experiments and comparison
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
3. Run the notebooks in order: `01_baseline.ipynb`, `02_llm_zero_shot.ipynb`, then `03_prompt_variants.ipynb`. The API calls in notebooks 02 and 03 are commented out and the evaluation reads the saved results in `data/`, so no API key is needed to reproduce the analysis; uncomment them to rerun the LLM.

## Tools

Python, pandas, scikit-learn, SciPy, Jupyter, Groq API, Git.
