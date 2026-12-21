# GAIA2 / ARE Setup

CONTRAMEM runs on the GAIA2 CLI environment from Meta's Agent Research
Environments repository. The benchmark and its container images are not
vendored here.

## 1. Install CONTRAMEM

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e . --no-build-isolation
```

## 2. Install GAIA2/ARE

Clone the upstream repository under `external/`:

```bash
mkdir -p external
git clone https://github.com/facebookresearch/meta-agents-research-environments.git \
  external/meta-agents-research-environments-main
cd external/meta-agents-research-environments-main
git checkout 7946367413129784139e785ae4c351090002a0bb
cd ../..
```

This commit is the interface tested by the release. Follow the upstream
instructions to install the GAIA2 CLI, runner, Node dependencies, Podman, and
the OpenClaw image.

Set the checkout path in `.env`:

```bash
ARE_ROOT=external/meta-agents-research-environments-main
```

## 3. Configure Providers

```bash
cp .env.example .env
python scripts/09_configure_keys.py
python scripts/10_test_model_keys.py --provider all
```

The released profiles use:

- GPT-5.5 through an Azure/OpenAI-compatible endpoint;
- Claude Sonnet through Anthropic;
- DeepSeek through an OpenAI-compatible endpoint;
- GPT-5.5 as the evaluator when LLM judgment is required.

Secrets remain in `.env` and runner configs reference only environment
variable names.

## 4. Prepare Scenario Manifests

Create fixed reference and held-out subset manifests for each ability. Use the
same manifest for every model and memory condition being compared. The paper
split identifiers are provided in
`protocol/main_split_seed20260610.json`.

## 5. Choose the Runtime

- Execution, Search, Ambiguity, and Adaptability use the standard runtime.
- Time uses the temporal runtime under `patches/time_runtime/`.

Installation and image-build instructions are in
`docs/RUNTIME_INTEGRATION.md`.
