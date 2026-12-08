# Telecom Customer Service Agent with Generative AI (Text + Voice)

A **policy-aware AI agent** that automates telecom customer service from start to finish. It understands what the customer wants, calls the right backend tool, looks up company policies and plans with **RAG**, and answers by **text or voice**.

Built on **Qwen2.5‑32B‑Instruct**, fine-tuned with **QLoRA** (Unsloth) on ReAct-style conversations.

**Intent accuracy 84.2%, tool selection 85.7%, conversation closing 90.9%.**

> Course project for **EEMAI-661 Generative AI**, Professional Master in Artificial Intelligence, King Abdulaziz University (Spring 2026). It is a precursor to my master's applied project on autonomous telecom customer service agents.

## Architecture

```
            🎤 Voice                              💬 Text
               │                                    │
     faster-whisper (STT)                           │
               └──────────────► Customer query ◄────┘
                                     │
                    ┌────────────────▼────────────────┐
                    │   BRAIN: Qwen2.5-32B + LoRA     │
                    │   ReAct loop (≤ 3 steps)        │
                    │   Thought → Action → Observation│
                    └───────┬─────────────────┬───────┘
                            │                 │
              ┌─────────────▼──────┐   ┌──────▼──────────────────┐
              │ HANDS: Tool calls  │   │ KNOWLEDGE: RAG          │
              │ customer profile,  │   │ ChromaDB + MiniLM       │
              │ bills, tickets,    │   │ • company policy        │
              │ plan changes, …    │   │ • plans & packages      │
              └────────────────────┘   └─────────────────────────┘
                                     │
                               Final Answer ──► Edge-TTS 🔊
```

### Tools available to the agent
`get_customer_profile` · `get_bill_details` · `check_network_status` · `create_ticket` · `change_phone_number` · `transfer_line_ownership` · `recommend_optimal_phone_plan` · `change_phone_package` · `change_internet_package` · `query_policy_handbook` · `query_plans_and_packages`

### Policy guardrails (in the system prompt and training data)
- Ask for and verify the customer's phone number **before** any account-specific action.
- Answer general questions (plans, policies) **without** asking for personal data.
- Use **retrieved** policy text and never make up prices or rules.

## Fine-tuning

| Setting | Value |
|---|---|
| Base model | Qwen2.5‑32B‑Instruct (4-bit) |
| Method | QLoRA via Unsloth, r = 32, α = 16, all attention + MLP projections |
| Data | ReAct-formatted multi-turn conversations (ChatML), 80/20 split |
| Training | 100 steps, lr 2e‑4, effective batch 8, AdamW 8-bit, best checkpoint by eval loss |
| Trick | Truncated assistant turns at `Observation:` so the model learns to *stop and wait* for real tool output instead of inventing it |

## Example (text mode)

```
Customer: what is my balance
Agent:    Thought: Account-specific inquiry → I must ask for the phone number first.
          Final Answer: Welcome! To check your balance, please provide your 10-digit number starting with '05'.

Customer: 0500000001
Agent:    Action: get_customer_profile(phone_number="0500000001")
          Final Answer: Thank you, Omar. Your account balance is currently 0.0 SAR.

Customer: my phone number is 0500000002, the internet plan is Baity 200
Agent:    Action: change_internet_package(phone_number="0500000002", new_internet_plan="Baity 200")
          Final Answer: Your home internet plan has been changed from Baity 300 to Baity 200.
```
*All customer data comes from a mock database and is fictional.*

## Evaluation

Tested on 19 held-out conversations, checking whether the agent's first move matches the expected one (call a tool, ask for info, or answer directly):

| Metric | Score |
|---|---:|
| Overall intent accuracy | **84.2%** (16/19) |
| Tool selection accuracy | **85.7%** (6/7) |
| Conversation closing accuracy | **90.9%** (10/11) |

The most common mistake is calling `query_plans_and_packages` when the expected move was to ask a clarifying question first. The agent is *over-eager to help* rather than unsafe.

## Project structure

```
telecom-voice-agent/
├── notebooks/telecom_voice_agent.ipynb   # tools, RAG, fine-tuning, text agent, voice agent, evaluation
├── requirements.txt
└── README.md
```

## How to run

> ⚠️ Fine-tuning a 32B model needs a large GPU (developed on an NVIDIA RTX PRO 6000 with 96 GB). The notebook keeps its outputs, so you can see the results without re-running it.

The notebook expects these files in the working directory: `mock_database.json`, `stc_tools.json` (tool schemas), `stc_training_data.jsonl` (training conversations) and policy/plan `.txt` documents for the vector DB. The voice mode uses Colab's microphone bridge.

## Team

- **Abdullah Alharthi**
- Salman Alshareef
- Raddah Alzahrani

## Tech stack

Qwen2.5 · Unsloth · PEFT/QLoRA · TRL (SFTTrainer) · LangChain · ChromaDB · Sentence-Transformers · faster-whisper · Edge-TTS · PyTorch · Google Colab
