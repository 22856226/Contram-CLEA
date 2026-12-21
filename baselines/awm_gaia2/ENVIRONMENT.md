# Frozen Environment

## Data

- Bundle: `data/awm_no_memory_raw_sanitized`
- Build split: `reference`
- Evaluation split: frozen balanced `heldout`
- Abilities: Execution, Search, Ambiguity
- Source agents: GPT-5.5, Claude Sonnet 4.6, DeepSeek V4 Pro
- Raw source pool: 40 tasks per model and ability
- AWM induction filter: verifier-passing trajectories only

## Models

- Workflow builder: GPT-5.5, high reasoning effort
- Target agent: GPT-5.5, no explicit extended-thinking override (`thinking=off`
  in the GAIA2 runner config)
- Judge: GPT-5.5, identical to the matched main-experiment condition

The default builder reads `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_BASE_URL`, and
optionally `AZURE_GPT55_DEPLOYMENT` from the repository `.env`. Keys are never
written to prompts, configs, reports, or artifacts.

## Runtime

- Image tag: `localhost/gaia2-oc:awm`
- Timeout: 300 seconds
- Concurrency: 2
- Pass policy: pass@1
- Memory delivery: one full ability-specific library at task start
- Retrieval, pre-tool, JIT, and dynamic reinjection: disabled

The AWM adapter is installed only while building the isolated image. Its restore
step returns the host renderer and Dockerfile to their exact previous hashes.
