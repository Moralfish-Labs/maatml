# MaatML studio

Open MaatML in WorkStudio or WorkServer. The app uses the signed-in Flow
account. Projects, drafts and run history belong to that account. Flow
controls access to the studio and to each job. There is no separate login.

## Configure a training host

Use the Flow build that provides the `chart` UI extra and `provider.manage`.
Review the package, including its guest code, before approving its revision.
Use the signed Hub package `neyru.maatml` when published. For a local
installation, use a copy named `custom.maatml` with that exact slug in both
`app.json` and `node.json`. Run `flow apps validate PATH_TO_LOCAL_COPY` to see
the local digest. Each variant has a different digest.
Install this version of MaatML in the training environment. The Python package
provides both `maatml` and `maatml-studio`. The latter runs one request over
standard input and output and needs no additional service. For local testing
its equivalent is `python -m maatml.studio`. Studio requires POSIX file locking.

In the Flow data directory, add an entry to the operator-owned
`app-providers.json` for the installed slug. Use the reviewed package digest
and the absolute path to the Python console script in your environment.

```json
{
  "custom.maatml": {
    "digest": "<reviewed 64-character app digest>",
    "executable": "/srv/venv/bin/maatml-studio"
  }
}
```

When upgrading from the earlier embedded integration, keep the same Flow
data directory and account, and preserve the projects and `maatml.json`.
Use a matching host and app revision. Review the new digest and grant
`provider.manage` before using the app. A previous app-specific pin cannot
authorize this integration. Install through the normal app review
process, grant the requested capabilities and use an account with
`ManageTraining`. A package name alone does not grant training access.

Job submissions require a dedicated Flow host, permission for model training
and an existing external job policy permitting the relevant command. A shared
server can inspect projects but refuses job launches. The app does not change
these settings. The host resolves the installed `maatml` command on its PATH.
Use a training environment that already contains the required model and
plugin dependencies. Jobs run with Flow's scrubbed environment.

## Register trusted model folders

Put `maatml.json` in the host's Flow data directory (overridden by
`FLOW_STUDIO_DIR`). Only the operator should have write access to this file,
the templates and the training storage. A recipe can execute Python plugins.
Only register reviewed, self-contained recipes with relative input paths.
Keep credentials and unrelated files out of the input list. The example uses
the support-ticket-triage example from the MaatML checkout. Replace the sample
directory with its absolute path on the training host.

```json
{
  "templates": [{
    "id": "tickets",
    "name": "Support ticket triage",
    "path": "/srv/models/support-ticket-triage",
    "seed": "datasets/samples/seed_samples.jsonl",
    "requestField": "request",
    "targetField": "expected_output",
    "settings": {
      "epochs": 3,
      "batchSize": 4,
      "learningRate": 0.0001,
      "loraRank": 8
    },
    "files": [
      "datasets/schema.json",
      "datasets/prompt_spec.json",
      "datasets/samples/test_prompt_set.jsonl",
      "triage_plugin/__init__.py",
      "triage_plugin/constants.py",
      "triage_plugin/metrics.py",
      "triage_plugin/validator.py"
    ]
  }],
  "targets": []
}
```

MaatML stages `model.yml`, the editable JSONL seed and the named regular files.
The editor accepts up to 7 MiB per draft. The template remains unchanged.
Do not repoint an existing template ID at an unrelated model.

## Run and inspect an experiment

1. Create a project from a registered template. In Datasets, review the
   request and target columns. Save any edits, then run Prepare to check the
   recipe against a snapshot. Training also prepares its own frozen inputs.
2. In Training, review the target and settings. Select Train. Flow runs
   `maatml run . --until evaluate` with numerical training overrides and a
   progress file. A failed gate can still produce a useful evaluation report.
3. Reopen the project to reconnect. Flow persists job identities separately
   from the app. Live metric history samples the latest progress on refresh.
   Resume requires a compatible interrupted run, unchanged input hashes
   and a verified MaatML checkpoint manifest. Recovery is manual.
4. Compare experiments and inspect the frozen split counts and family coverage
   using the snapshot link. Restoring a snapshot replaces a clean draft in the
   open view. It leaves past runs and the operator recipe unchanged.

## Independent evaluation and exports

Studio app 0.3 requires provider protocol 3. Upgrade the provider and the
training CLI together, then register the digest of the updated app. The
provider replies to `list` with `studioProtocol: 3`. App and training targets
must use a build supporting `evaluate --no-record-gates`, `export --parity-prepared` and `infer`.

For an image recipe, declare `requestField` as `image`. Use `targetField`
`expected` for the bundled multitask example or `expected_output` for the
VLM example. Include the benchmark, schema, plugin modules, template images
and required local model assets in the reviewed file list. The host must have
the corresponding dependencies and pretrained weights. Use the dataset
generator in each example to populate images before registration.

Studio uploads images to content-addressed project storage. The JSONL
contains references, with a separate digest for each frozen input. An image
may have several prompts within a single split group. An evaluation image
cannot duplicate a training image. The VLM example requires `gt` with
`scene`, `shape_counts`, `arms` and `stance` for independent scoring.

Use **Import test set** to upload labeled JSON or JSONL separately from the
training draft. The provider stores an immutable population identified by its
content hash. It rejects duplicate requests and checks for overlap with
prepared training requests before running the evaluation. The optional
exact-match goal is a review target, independent of the recipe gates.

**Evaluate** runs with an explicit checkpoint and split, `--gate`, `--cache`
and `--no-record-gates`. The latter keeps the separate evaluation from
overwriting the production record. Reports and caches are stored by job
under `output/studio-evaluations`. **Review predictions** joins the cache to
the fingerprinted population. Comparisons require identical inputs and labels.
Treat saved reports and predictions as potentially sensitive project data.

**Export** requires successful production gates for the chosen checkpoint.
**Verify export** checks production evidence and manifest integrity. Use
**Test offline** to evaluate the exported model directly on the
benchmark or another set. This leaves the export directory intact. The TAR
download streams in bounded chunks using the updated Flow host. Use
WorkStudio or a secure browser with a file system save picker. The legacy
in-memory download path is limited to 1 GiB per file.

The vision multitask recipe exports ONNX and runs the same production
gates on the exported model against the prepared benchmark. Parity reports
live outside the bundle under `output/studio-parity`. After verification,
**Try one example** submits an unlabeled local prediction as a separate
Flow job. Inputs and outputs are stored under `output/studio-inference`
and should be treated as private. This operation does not record gates.

**Serving** is optional. A serving job uses the selected machine's MaatML
HTTP default, loopback port 8080. The studio does not expose a remote
inference port to the network. Stop it in Serving.

## Optional remote training

This version supports Slurm partitions with private shared storage.
The Flow host needs a working Slurm client, remote transfers permitted and a
policy that already permits the scheduler. The configured partition must
provide `maatml` on compute nodes and mount the same absolute work path.
Use a dedicated directory accessible only to the training account. For
example, a target entry can be
`{"id":"gpu","name":"GPU cluster","root":"/mnt/private/maatml","partition":"gpu"}`.

MaatML checks the shared snapshot cache and the app displays changed files before
staging. A change to the preview invalidates the confirmation. Flow starts
one task with `srun` and monitors it through the durable job registry.
The app reads progress and reports from shared storage and caches summaries
locally on refresh. Model bytes stay there until requested. If the mount is
unavailable, previously cached reports remain available. Direct SSH hosts
are outside this version.
