# MaatML

MaatML is where a small, task-specific model is built, weighed, and packaged,
across **text, vision, and vision-language**. One declarative `model.yml` drives
**prepare → train → evaluate → export → serve**. The runtime is where the model
answers.

**What makes it different:** correctness is checked *outside* the model by
[validators](lifecycle.md). The same validator gates your synthetic **data** and
your **evaluation**, and can guard your **live inference**: `maatml serve` runs
it per request on `/predict?validate=1`, and on every response under
`--enforce`, where a failing output is rejected with HTTP 422. So a MaatML model
ships with a contract, not just weights. That validator-gated
*data → eval → serving* loop, now across modalities, is what general
fine-tuning tools leave out.

**Install a released package from PyPI:**

```bash
pip install maatml
pip install "maatml[ml]"       # training stack
pip install "maatml[ml,vision]"  # + torchvision and ONNX (vision / VLM examples)
```

- Site: [maatml.pages.dev](https://maatml.pages.dev)
- PyPI: [pypi.org/project/maatml](https://pypi.org/project/maatml/)
- Source: [github.com/Moralfish-Labs/maatml](https://github.com/Moralfish-Labs/maatml)

## Documentation

- [Get started](getting-started.md): install, smoke-test, train and serve a model
- [The validator-gated lifecycle](lifecycle.md): the core idea, end to end
- [The data flywheel](flywheel.md): generation, distillation, ingestion and reviewed captures
- [CLI reference](cli.md) and [model.yml reference](skill/references/model-yml.md)
- [Troubleshooting](troubleshooting.md): installation, data, gates and recovery
- [Contributing](contributing.md): development and documentation checks
- [Evidence](evidence.md): derived floors, the ship decision, operating points, named populations, licences, portable runs
- [Orchestration and recovery](orchestration.md): CLI ownership, remote workers, checkpoint continuation and portable evidence
- [Rollouts](rollouts.md): candidate-ranking and free-text environment verification, DAgger, filtered imitation and GRPO
- [Serving & deployment](serving.md): `maatml serve`, served-model parity (`served_http` / `serve_parity`), adapter/GGUF exports, ONNX/edge, and vLLM (VLMs)
- [Plugin author guide](plugins.md): register trainers, validators, metrics, exporters, generators
- [Examples](examples/index.md): four reference models, from support-ticket triage to a vLLM-servable VLM

Canonical references in the repo:

- [README.md](https://github.com/Moralfish-Labs/maatml/blob/main/README.md): install, CLI overview, examples
- [ROADMAP.md](https://github.com/Moralfish-Labs/maatml/blob/main/ROADMAP.md): tranche status
- [CHANGELOG.md](https://github.com/Moralfish-Labs/maatml/blob/main/CHANGELOG.md): release notes

## Quick CLI map

| Command | Purpose |
|---------|---------|
| `maatml prepare` | Build train/val/test splits (with optional `dataset.train_samples`) |
| `maatml train` | Fine-tune (LoRA / QLoRA / full / DPO / ORPO / `filtered_imitation` / `grpo` / vision / VLM); `--resume`, `--progress-file` |
| `maatml evaluate` | Validator + metrics + eval gates on local checkpoints or live endpoints (`served_http` / `serve_parity`); `--gate`, `--cache`, `--out`, `--blind` |
| `maatml gates derive` / `ship-check` / `operating-point derive` | Floors from reports, the release verdict, the val-derived threshold ([evidence](evidence.md)) |
| `maatml runs` / `report` | The run registry (`--pack` / `--adopt` to move a run); the evidence document from the records alone |
| `maatml snapshot` | Capture a complete mid-run checkpoint into a portable backup bundle without stopping training |
| `maatml export` | Bundle checkpoint (safetensors / gguf / mlx / adapter / onnx) + `manifest.json` |
| `maatml compile` / `manifest amend` | Target compilation and checksummed additions to an export |
| `maatml verify` | Recompute sha256 of manifest files and flag unlisted files under the export |
| `maatml serve` | JSON inference API (`http` / `anthropic` / plugins), validator inline (`/predict?validate=1`, `--enforce`) |
| `maatml datagen` / `distill` / `ingest` / `mint` | Validator-gated [data flywheel](flywheel.md) |
| `maatml run` / `plan` | Fixed lifecycle (`--resume`, `--progress-file`) and freshness planning |
| `maatml rollout` | Environment-verified episodes (candidate-ranking or `free_text`) and optional teacher labels |

See the [Plugin author guide](plugins.md) for registering generators, exporters,
validators, and metrics.

## Release boundary

These docs describe **0.22.0**, including the [multimodal Studio provider](studio.md),
independent evaluation, verified offline exports and plugin packages installed per model folder, served-model parity, reasoning-span
loss masking, free-text rollouts, filtered imitation, environment-verified GRPO,
spec-checked adapter export,
regular-expression LoRA targets, processor-aware SFT trainers,
multimodal GGUF companions, checkpoint snapshots, per-prediction evidence, streaming preparation, corrective train-only inputs, population
safeguards, rollouts and tool-call chat training. Upgrade older installations
to use these features. The repository changelog distinguishes shipped releases
from future Unreleased work.
Model recipes and task plugins remain independent of the framework, while
external orchestrators manage compute, storage and monitoring.
