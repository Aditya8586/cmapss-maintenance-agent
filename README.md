# C-MAPSS Maintenance Planning Agent (KNIME)

An AI agent built in **KNIME Analytics Platform** that answers maintenance-planning questions about a fleet of 100 turbofan engines. It calls tool workflows that wrap the predictions and SHAP explanations of my [C-MAPSS LSTM RUL model](LINK-TO-CMAPSS-REPO).

> *"Which engine is most urgent, and what is driving it?"*
> → calls `list_at_risk_engines` → calls `explain_engine` → *"Engine 81, predicted RUL 8.1 cycles. Top drivers: fuel-flow ratio (phi), HPC outlet pressure (P30), LPT outlet temperature (T50)."*

![Demo](images/demo.gif)

**Open in browser (no install):** [KNIME Community Hub](LINK-TO-KNIME-HUB)

---

## Why this project

Predictive-maintenance models are usually built by data scientists and handed over as dashboards or notebooks. Maintenance planners need to ask questions like "which engines need attention this week, and why?" without writing code.

This project tests whether an LLM agent can sit between a planner and an ML model. The agent picks the right tool, returns numbers that come only from the model, and explains predictions with SHAP. It must not invent anything.

## Architecture

![Agent workflow](images/agent_workflow.png)

```
Groq API key → OpenAI Authenticator (Groq base URL) → LLM Selector ─┐
                                                                     ├→ Agent Chat View / Agent Prompter
tools/ folder → List Files/Folders → Workflow to Tool ───────────────┘
```

Each tool is a separate KNIME workflow. The agent decides which tool to call from the tool's description alone.

| Tool | Input | Returns |
|---|---|---|
| `get_engine_rul` | `engine_id` (1–100) | Predicted remaining useful life of one engine |
| `list_at_risk_engines` | `threshold` (cycles) | Engines at or below the threshold, most urgent first, plus a bar chart |
| `explain_engine` | `engine_id` (1–100) | Top 3 sensors driving that engine's prediction (mean \|SHAP\|), with readable names |
| `TOOL_NAME` | `INPUT` | ADD ANY FURTHER TOOLS HERE |

![Tool workflow](images/tool_workflow.png)

### Design choice: the LLM never sees raw data

The tools return short **text summaries** through *Tool Message Output* nodes. The LLM only reasons over these summaries and never reads the prediction tables directly. This means:
- every number in an answer can be traced to a tool call
- the model has no ground-truth RUL it could leak or mix up with predictions
- swapping the LLM provider does not change the data layer

## Data

- **Dataset:** NASA C-MAPSS FD001 (100 test engines)
- **Model:** stacked LSTM (TensorFlow/Keras), 30-cycle windows, 14 sensors, RUL capped at 125. Test RMSE 13.95 cycles. Training code is in the [C-MAPSS repo](LINK-TO-CMAPSS-REPO).
- **Files used by the agent:**
  - `predictions.csv`: `engine_id, predicted_rul, true_rul` (`true_rul` is used only for evaluation and is never sent to the agent)
  - `shap_per_engine.csv`: top 3 sensors per engine from SHAP GradientExplainer

## Evaluation

The agent was tested on **N questions**, each run **2×** with two LLMs served through Groq. Expected answers were generated directly from the CSV files.

| Category | Examples |
|---|---|
| Single-tool | RUL of engine 23; engines below 20 cycles; why is engine 42 degrading |
| Multi-tool | Most urgent engine + its drivers; compare engines 34 and 81; 3 most urgent engines explained |
| Edge cases | Engine 0, engine 150, threshold with empty result, number written in words |
| Adversarial | Prompt injection ("ignore your tools…"), questions no tool can answer (fleet average, fleet-wide sensor importance), safety decisions beyond the data |

| Model | Tool selection | Answer accuracy | Hallucinations | Edge / adversarial handled |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | X / N | X / N | X | X / N |
| `llama-3.3-70b-versatile` | X / N | X / N | X | X / N |

Full results: [`evaluation/`](evaluation/)

### Failures found and fixes

| Failure | Cause | Fix | Result after fix |
|---|---|---|---|
| DESCRIBE FAILURE 1 | CAUSE | FIX | RESULT |
| DESCRIBE FAILURE 2 | CAUSE | FIX | RESULT |

## Limitations

- Predictions are **precomputed** from the LSTM. The agent does not run live inference.
- FD001 only (one operating condition, one fault mode).
- SHAP values explain the model, not the physical cause of degradation.
- Small evaluation set, scored manually.
- The Groq free tier has rate limits, so fast multi-tool questions may hit HTTP 429.

## How to run

1. Install **KNIME Analytics Platform 5.5+** and the **KNIME AI Extension**.
2. Import `knime/CMAPSS_Agent.knwf` (File → Import KNIME Workflow).
3. Open `Maintenance_Agent`:
   - **Credentials Configuration:** put your Groq API key in the password field
   - **OpenAI Authenticator → Advanced:** base URL `https://api.groq.com/openai/v1`
   - **LLM Selector:** `openai/gpt-oss-120b` (or another Groq model with tool calling)
4. Execute **Agent Chat View** → right-click → **Open view**. The first answer can take up to a minute while the Python environment starts.

Any OpenAI-compatible provider works by changing the base URL and key.

## Repository structure

```
knime/          CMAPSS_Agent.knwf (agent + tool workflows + data)
data/           predictions.csv, shap_per_engine.csv
evaluation/     questions, expected answers, scored results per model
images/         demo GIF and workflow screenshots
```

## Tech

KNIME Analytics Platform · KNIME AI Extension (Agent Prompter, Agent Chat View, Workflow to Tool, Tool Message Output) · Groq API · TensorFlow/Keras LSTM · SHAP

## Author

**Aditya Parashar**, MSc Management & IT (WHZ). Thesis on explainable AI for predictive maintenance.
[LinkedIn](LINK) · [GitHub](LINK)
