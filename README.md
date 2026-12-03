# Cost- and Latency-Aware Model Routing for AI Agents

This experiment routes four-option questions between **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`, Google AI Studio) and **GPT OSS 120B** (`openai/gpt-oss-120b`, historical Groq responses). It uses frozen MiniLM embeddings and logistic regression. The new checkpoint and results live in `runs\stem-gemini-35`. The original Ollama/Groq experiment in `runs\stem` and the previous Gemma, Luna, and Gemini 2.5 runs stay separate.

## 1. Configure Google AI Studio

Open **Windows Command Prompt** in the project folder. If you do not have a virtual environment, run `python -m venv .venv` with Python 3.11 or newer.

```cmd
.venv\Scripts\python.exe -m pip install -r requirements.txt
notepad .env
```

Add and save your [Google AI Studio API key](https://aistudio.google.com/apikey) in the ignored `.env` file.

```dotenv
GEMINI_API_KEY=your_gemini_key_here
```

An existing terminal environment variable takes precedence. The official `google-genai` SDK sends requests directly to the Gemini Developer API. It requests one letter, uses the model's default minimal thinking setting, and measures request latency. The parser normalizes clear answers to A/B/C/D.

## 2. Verify access and test five questions

```cmd
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 check-model
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 collect --source-run-dir runs\stem --max-requests 5
```

The access check makes one small request on a separate arithmetic question and stores the result outside the benchmark. The five-question smoke test starts from the same checkpoint as the full collection and caps API attempts, including retries, at five.

## 3. Collect the remaining questions when approved

```cmd
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 collect --source-run-dir runs\stem
```

The collector opens the source checkpoint read-only, copies the original 300 questions and answer keys, and copies all 300 Groq results unchanged. It skips completed Gemini questions and commits each result, including correctness, usage, latency, and estimated paid-tier cost. API errors are recorded separately. A clear API response with no parseable letter counts as incorrect. Collection and training make zero Groq API calls.

HTTP 429 stops collection and preserves the cooldown. Daily quota errors pause until the next Pacific midnight. Check the AI Studio project's limits if it reports a zero quota. Temporary HTTP 500 and 503 errors get at most two retries in an invocation per question. Timeouts and other unclear request outcomes are saved for review because the request may have completed remotely. Confirm the previous collector stopped and review provider usage before using `--retry-uncertain`.

## 4. Train and evaluate when approved

```cmd
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 train
type runs\stem-gemini-35\metrics.csv
type runs\stem-gemini-35\subject_metrics.csv
type runs\stem-gemini-35\routing_decisions.csv
start "" "runs\stem-gemini-35\comparison.png"
start "" "runs\stem-gemini-35\validation_tradeoffs.png"
start "" "runs\stem-gemini-35\accuracy_vs_groq_usage.png"
```

The original sampling and splitting seed is 42. Each provider pair stays together in the original 180/60/60 train, validation, and test split. MiniLM encodes the question stem and four choices locally. The encoder stays frozen. Training fits only logistic regression. If only one provider is correct, it gets the label. When both are correct, lower estimated cost wins and latency breaks a tie. When both are wrong, lower estimated cost plus latency weighted by `--usd-per-second` wins. The default weight is $0.00001 per second.

The validation sweep considers fixed-provider policies and learned thresholds. The default selects among policies with the highest validation accuracy, then prefers lower estimated cost and lower latency. It imposes no routing percentage. The selected policy is evaluated once on the held-out questions. `metrics.csv` compares **Always Gemini 3.5 Flash-Lite**, **Always Groq**, and **ML Router**. The run also writes a trained `router.joblib`, per-question predictions, subject metrics, routing counts and percentages, and validation trade-off data. Only load router artifacts you trust.

Savings compare paid-tier reference estimates. Gemini Standard rates per million tokens are **$0.30 text input, $0.03 cached input, and $2.50 output including thinking**. The estimate uses reported tokens and excludes cache storage, tools, taxes, and credits. Gemini requests served under Google's free quota incur $0 in token charges. Actual billing is determined by your API project's billing records. Groq uses the original **$0.15 per million input tokens and $0.60 per million output tokens** reference assumptions. The latency comparison uses historical Groq measurements and includes local embedding and prediction time for learned routing. [Google pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Google rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

## 5. Route by question difficulty

```cmd
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 ask "What is 1 + 1?" "1" "2" "3" "4"
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 ask --live "What is 1 + 1?" "1" "2" "3" "4"
```

The default policy sends one-operation arithmetic and recognized short factual recall to Gemini as simple questions. It also sends arithmetic with two or three operations and recognized short percentage, summary-statistic, and unit-conversion questions to Gemini as medium questions. Complex questions and prompts outside those rules go to Groq. The preview includes the difficulty and routing reason. Use `--live` to call the selected provider and display its answer. Set `GROQ_API_KEY` in the ignored `.env` file to answer Groq-routed questions. Plain `ask` previews the decision. Use `ask --policy ml` to compare the existing trained classifier on the same question.

To replay the difficulty policy on the original held-out questions, choose an empty output directory. The command uses saved responses and prices from the benchmark. The latency estimate adds measured rule evaluation time to the historical provider latency.

```cmd
.venv\Scripts\python.exe router.py --run-dir runs\stem-gemini-35 evaluate-difficulty --output-dir runs\stem-gemini-35\difficulty-replay
type runs\stem-gemini-35\difficulty-replay\metrics.csv
```
