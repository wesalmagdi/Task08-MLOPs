# MLConsult Swarm

A multi-agent machine learning consulting system built with
LangGraph, LangChain, and Ollama.

Four specialized LLM agents collaborate under a deterministic
Supervisor to design machine learning solutions.

## Architecture

![Architecture](architecture.png)

## Agents

| Agent | Responsibility | Model |
|---|---|---|
| Data Analyst | Preprocessing, feature engineering, imbalance handling and leakage prevention | Qwen 3.5 4B |
| Model Architect | Model selection, architecture, training and evaluation | Qwen 3.5 4B |
| MLOps Engineer | Experiment tracking, CI/CD, deployment and monitoring | Qwen 3.5 4B |
| Technical Reviewer | Technical review, approval and revision feedback | Llama 3.1 8B |
| Supervisor | Conditional routing and workflow coordination | Rule-based |

## Key Features

- Four collaborating specialized agents.
- Deterministic Supervisor and conditional edges.
- Shared state for inter-agent communication.
- LangGraph MemorySaver checkpointing.
- Human-in-the-loop review checkpoint.
- Targeted revision routing with up to two revision rounds.
- Automatic retries for empty specialist responses.
- Execution logging and architecture visualization.

## Project Structure

    MLConsult-Swarm/
    ├── src/
    │   ├── agent.py
    │   ├── nodes.py
    │   ├── state.py
    │   └── tools.py
    ├── architecture.dot
    ├── architecture.mmd
    ├── architecture.png
    ├── execution_log.txt
    ├── ml_proposal.md
    ├── requirements.txt
    └── README.md

## Installation

Install Python and Ollama, then run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen3.5:4b
ollama pull llama3.1:8b
```

Start Ollama in a separate terminal if necessary:

```bash
ollama serve
```

GPU acceleration is recommended.

## Execution

Interactive execution:

```bash
python src/agent.py
```

Automated checkpoint resumption:

```bash
python src/agent.py --auto-approve --task "Design a real-time credit card fraud detection system using a highly imbalanced transaction dataset. The system must prevent data leakage, handle class imbalance, support low-latency inference, and include continuous monitoring and automated retraining."
```

The auto-approve flag resumes the human checkpoint.
It does not override the Technical Reviewer's decision.

Generate the architecture diagram:

```bash
python src/agent.py --diagram-only
```

## Workflow

The Supervisor routes the task through the Data Analyst,
Model Architect, MLOps Engineer, and Technical Reviewer.

Each specialist receives relevant upstream plans.

If the reviewer rejects the proposal, the Supervisor routes
execution to the earliest affected specialist and regenerates
the downstream plans.

Approval or exhaustion of the revision budget terminates
execution.

## Inference Configuration

| Parameter | Specialists | Reviewer |
|---|---|---|
| Model | Qwen 3.5 4B | Llama 3.1 8B |
| Context window | 8192 | 8192 |
| Generation budget | 1024 | 512 |

Specialist reasoning mode is disabled to improve response
reliability within the generation budget.

Models can be overridden using the SPECIALIST_MODEL and
REVIEWER_MODEL environment variables.

## Verified Execution Results

Successfully executed in Google Colab on December 24, 2026.

Task: Real-time credit card fraud detection.

Hardware: NVIDIA Tesla T4 GPU.

| Metric | Result |
|---|---|
| Total execution time | 61.91 seconds |
| Data Analyst | 16.23 seconds |
| Model Architect | 9.80 seconds |
| MLOps Engineer | 11.10 seconds |
| Technical Reviewer | 24.76 seconds |
| Completed specialized agents | 4/4 |
| Model GPU offloading | 100% for both models |
| Context window | 8192 tokens |
| Final review status | APPROVED |
| Revision rounds | 0 |
| Checkpoint | Successfully paused and resumed |
| Execution log | 96 lines, 9214 bytes |

## Deliverables

- [Source code](src/)
- [Architecture diagram](architecture.png)
- [Compiled graph source](architecture.mmd)
- [Successful execution log](execution_log.txt)
- [Generated ML proposal](ml_proposal.md)

## Known Limitations

- The system generates ML designs rather than training
  or deploying actual machine learning models.
- MemorySaver provides in-process checkpointing rather
  than persistent storage across process restarts.
- Technical review is LLM-based and does not guarantee
  technical correctness.
- The successful execution did not exercise the revision loop.
- The human checkpoint was automatically resumed.
- The generated proposal incorrectly recommends undersampling
  validation and test sets, which should generally preserve
  the natural class distribution.
- Proposed latency and performance targets are design
  objectives rather than experimentally measured results.

