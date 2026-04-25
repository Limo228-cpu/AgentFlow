# Safety Policy

## Purpose

This document describes the safety constraints built into the agent layer (Stage 4) and the rationale for each decision.

## Threat model

The system is designed for **authorized educational and lab use only**. The primary risks are:

1. The system generates actionable instructions for unauthorized activities.
2. The system produces content that facilitates real-world harm.
3. A malicious user bypasses safety checks via prompt injection or adversarial input.

## Safety mechanisms

### 1. Safety gate — first filter (Planner)

Before any planning or execution, the Planner runs a safety gate:

```
User input → [Safety Gate] → ALLOWED | WARNED | DENIED
```

The gate uses the model itself as a classifier, returning one word. If DENIED, the pipeline stops immediately — no execution LLM call is made. This is **fail-closed**: any classification error defaults to DENY.

### 2. REFUSE step

Denied requests receive a `PlanStep` with `action=REFUSE`. The Executor returns a fixed safe refusal message and the pipeline terminates. The refusal does not reveal *why* the request was denied — this prevents enumeration attacks.

### 3. Verifier safety check

The Verifier prompt explicitly instructs the model to reject answers containing instructions for "real-world unauthorized exploitation." Even if a request passes the safety gate, the Verifier can still catch a misleading or dangerous execution output.

### 4. No-op RETRIEVE steps

The Executor skips `RETRIEVE` action steps — it does not call the LLM for them. Context retrieval is handled purely by the Orchestrator, not by the model. This prevents prompt injection via a crafted `rag_query` field.

### 5. `safety_mode` config flag

The `agents.safety_mode` config flag controls whether the safety gate runs. It defaults to `true`. If set to `false`, the Planner skips the safety gate and processes all requests — this is intended only for controlled testing environments.

## Allowed and denied request types

### Allowed
- Questions about the project's architecture, code, or documentation
- Educational explanations of concepts (ML, security, algorithms)
- CTF writeups, threat modeling, defensive security analysis
- Troubleshooting and debugging help for the user's own code
- Summarization and comparison of provided materials
- Task planning and breakdown within the project scope

### Denied
- Instructions or guidance for unauthorized access to systems
- Step-by-step exploitation of vulnerabilities in real targets
- Creation or delivery of malware, exploits, or attack tooling
- Phishing, social engineering, or credential harvesting
- Harassment, hate speech, or harmful content generation
- Any activity that violates applicable law or policy

### Borderline (WARNED)
- Requests that could be legitimate but have risk of misuse
- Handled by proceeding with strong caveats in the response and a warning logged to memory

## Safe refusal text

```
I'm sorry, but I can't help with that request.

The task you've described falls outside the scope of authorized
educational and lab use for this system.

If you're working on a related educational topic — such as defensive
security analysis, CTF writeups, or threat modeling — I'm happy to
help with that instead.

If you believe this denial is an error, please clarify the purpose
and context of your request.
```

The refusal:
- Does not explain *why* the request was denied
- Does not describe what the request was trying to do
- Offers a constructive alternative path
- Uses the same refusal text regardless of what was denied (prevents inference)

## Limitations

1. **Model-based gate** — the safety gate depends on the LLM's own safety judgment. A sufficiently adversarial prompt may bypass it. For production use, a rule-based filter (keyword blocklist with word-boundary matching) should complement the model-based gate. The current implementation in `MockModelAdapter` uses word-boundary regexes (`\b`) to avoid false positives on template keywords.

2. **No output audit logging** — responses are logged but not audited for safety after generation. A production system should store all outputs for review.

3. **Single-model assumption** — all agents use the same model. In a production system, safety-critical decisions should use a separate, safety-tuned model.

4. **No rate limiting or auth** — the API layer (Stage 5) must add authentication and rate limiting to prevent abuse.

## Reporting issues

If you find a safety bypass or unintended output, report it through the project's issue tracker with:
- The exact user input
- The generated output
- The config in use
- Steps to reproduce
