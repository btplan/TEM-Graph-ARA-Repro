# Skill: ARA Trace for Paper Reproduction

## 1. Skill Purpose

This skill is used when reproducing a research paper with Codex, Claude Code, or another coding agent, especially when the original code, data, or implementation details are incomplete.

The goal is not only to produce code and results, but to preserve a complete Agent-Native Research Artifact trace:

* What was attempted;
* What succeeded;
* What failed;
* Which outputs were invalidated;
* Which decisions changed the research route;
* Which claims are supported by evidence;
* Which claims are prohibited;
* Which reusable procedures should become future skills.

This skill should be used from the beginning of a reproduction project, not only at the end.

---

## 2. When To Use

Use this skill when:

* Reproducing a paper without fully available source code or data;
* Replacing unavailable paper data with substitute datasets;
* Running multi-stage experiments where intermediate outputs may later be invalidated;
* Using synthetic labels, weak labels, or proxy tasks;
* Comparing model variants, ablations, or baselines;
* Preparing a report for an advisor, group meeting, or ARA-style research artifact;
* Needing a complete audit trail for future agents to reproduce, debug, or extend the project.

---

## 3. Required ARA Directory Structure

At project initialization, create:

```text
ara/
├─ SPEC.md
├─ TASK_GRAPH.yaml
├─ EXPLORATION_LOG.md
├─ EVIDENCE.md
├─ CLAIMS.md
├─ REPRODUCTION_TRACE.md
├─ FAILURE_REGISTRY.md
├─ failure_registry.csv
└─ SKILLS/
   ├─ data-selection/SKILL.md
   ├─ preprocessing/SKILL.md
   ├─ model-training/SKILL.md
   ├─ evaluation/SKILL.md
   └─ ara-trace-reproduction/SKILL.md
```

Use project-specific skill names when needed, for example:

```text
ara/SKILLS/atom-localization/SKILL.md
ara/SKILLS/delaunay-graph-construction/SKILL.md
ara/SKILLS/egnn-defect-classification/SKILL.md
```

---

## 4. Core Rule

Every experimental stage must produce four kinds of records:

```text
code output
metric / figure output
ARA trace update
claim boundary update
```

Do not allow a stage to finish with only code and metrics.

Each stage must answer:

```text
What did we try?
Why did we try it?
What input did it use?
What output did it create?
Did the output remain valid?
What failed?
What was changed?
What evidence supports the claim?
What claim is forbidden?
What skill should be updated?
```

---

## 5. Stage Execution Protocol

For every stage, instruct Codex to follow this pattern:

```text
Before running:
1. State the stage goal.
2. State the exact input files.
3. State the exact output files.
4. State what will NOT be done in this stage.
5. State which ARA files will be updated.

During running:
1. Run only the requested scripts.
2. Do not silently fix or overwrite invalid outputs.
3. Do not fabricate metrics, files, or success.
4. Record errors and failed commands.

After running:
1. Summarize generated outputs.
2. Summarize validation commands.
3. Summarize failures or warnings.
4. Mark invalidated outputs.
5. Update EXPLORATION_LOG.md.
6. Update EVIDENCE.md.
7. Update CLAIMS.md.
8. Update TASK_GRAPH.yaml.
9. Update relevant SKILL.md.
```

---

## 6. Required Files and Their Roles

### 6.1 SPEC.md

Purpose: define the reproduction scope.

Must include:

```text
paper title
target method chain
available resources
unavailable resources
substitute data
engineering reproduction boundary
numerical reproduction boundary
claims allowed
claims forbidden
```

Example wording:

```text
This project is an engineering-level reproduction. It does not claim numerical reproduction of the original paper because the original source code and raw data are unavailable.
```

---

### 6.2 TASK_GRAPH.yaml

Purpose: machine-readable stage status and dependencies.

Each stage should record:

```yaml
stage_id:
  name:
  status: pending | running | completed | failed | superseded | invalidated
  input:
  output:
  depends_on:
  invalidates:
  evidence:
  notes:
```

When an output is replaced, mark it explicitly:

```yaml
stage3_raw_graph:
  status: invalidated
  reason: Built from wrong coordinate interpretation.
  superseded_by: stage3_corrected_graph
```

---

### 6.3 EXPLORATION_LOG.md

Purpose: chronological research diary.

Every stage entry should include:

```text
date/order
stage
goal
command run
result
failure/warning
decision
next step
```

Do not edit out failed routes. Failed routes are part of the ARA trace.

---

### 6.4 EVIDENCE.md

Purpose: link claims to raw outputs.

Each evidence entry must include:

```text
stage
goal
command
parameters
output files
metrics
figures
known limitations
claim boundary
```

Example:

```text
Stage 6 metrics are retained only as synthetic-task failure evidence. They cannot support real defect-recognition claims.
```

---

### 6.5 CLAIMS.md

Purpose: separate supported claims from prohibited claims.

Use this format:

```text
## Can Claim

- Engineering chain completed from input data to model diagnostics.
- Coordinate parsing issue was detected and corrected.
- Synthetic task was constructed and evaluated.

## Cannot Claim

- Cannot claim real defect recognition.
- Cannot claim synthetic labels are real ground truth.
- Cannot claim original-paper F1 was reproduced.
```

Update this file after every major result or failure.

---

### 6.6 FAILURE_REGISTRY.md

Purpose: human-readable negative result registry.

Each failure entry must include:

```text
failure_id
stage
symptom
root cause
how detected
fix or decision
affected outputs
evidence files
status
skill updated
```

Do not only record crashes. Also record scientific and methodological failures:

```text
wrong coordinate parsing
bad candidate data
invalid graph topology
domain shift
shortcut learning
weak coordinate injection
label leakage
unreliable synthetic labels
invalidated outputs
```

---

### 6.7 failure_registry.csv

Purpose: machine-readable failure trace.

Required columns:

```csv
failure_id,stage,symptom,root_cause,how_detected,fix_or_decision,evidence_files,affected_outputs,status,skill_updated
```

Status options:

```text
open
diagnosed
fixed
mitigated
invalidated
superseded
retained_as_negative_result
```

---

### 6.8 REPRODUCTION_TRACE.md

Purpose: reconstruct the whole project route.

Must include:

```text
current valid pipeline
invalidated pipeline
stage-by-stage input/output
route changes
why decisions changed
which files are current
which files must not be used
```

Example:

```text
Current valid pipeline:
outputs/stage1/selected_images.csv
-> outputs/stage2c/corrected_centers
-> outputs/stage3_corrected/graphs
-> outputs/stage4/graph_samples
-> outputs/stage7_geometry/geometry labels
-> outputs/stage8b enhanced EGNN
```

---

## 7. Mandatory Failure Logging Rules

Log a failure when any of the following happens:

### 7.1 Data Failure

Examples:

```text
candidate images are blurry
selected images do not contain required structure
dataset labels are missing
substitute dataset differs from original paper
metadata is incomplete
```

Required action:

```text
Record in FAILURE_REGISTRY.md and mark whether the data can be used for QA, failure case, or main training.
```

---

### 7.2 Parsing / Preprocessing Failure

Examples:

```text
coordinate columns read in wrong order
1-based vs 0-based index issue
x/y swapped
wrong image-label pairing
mask and image mismatch
```

Required action:

```text
Generate diagnostic overlays.
Do not proceed until corrected.
Mark old outputs invalidated.
```

---

### 7.3 Intermediate Representation Failure

Examples:

```text
graph edges are wrong
Delaunay topology is sparse
chain-like graph unsuitable for 2D graph task
graph samples too small
feature extraction inconsistent
```

Required action:

```text
Do not mark the whole stage failed if the program ran correctly.
Instead mark the sample as QA-only, auxiliary, or not_for_main_training.
```

---

### 7.4 Label Failure

Examples:

```text
weak labels are unreliable
synthetic labels dominate by intensity shortcut
normal class is not expert confirmed
line_defect_like is not real line defect
```

Required action:

```text
Set label_source explicitly.
Add limitation in CLAIMS.md.
Never call synthetic labels ground truth.
```

---

### 7.5 Model Failure

Examples:

```text
train high but test low
test normal_f1 = 0
loss near log(num_classes)
coordinate ablation inconclusive
baseline exploits shortcut
```

Required action:

```text
Run diagnostics before adding more models.
Separate model failure from data/task-design failure.
Record negative result as evidence.
```

---

## 8. Claim Boundary Rules

Every report must include:

```text
Can Claim
Cannot Claim
```

Use conservative wording.

Prefer:

```text
The pipeline was run end to end.
The synthetic task validates the engineering route.
The enhanced model can use coordinate features in a synthetic geometry task.
```

Avoid:

```text
The model recognizes real defects.
The original paper performance was reproduced.
The dataset contains true vacancy labels.
Synthetic line_defect_like equals real vacancy line.
```

---

## 9. Evidence Grounding Rules

Every major claim must point to at least one evidence file.

Examples:

```text
Coordinate parsing was corrected:
- outputs/stage2b/alignment_overlays/
- outputs/stage2c/corrected_overlays/
- ara/EVIDENCE.md

Old graph was invalidated:
- ara/TASK_GRAPH.yaml
- ara/REPRODUCTION_TRACE.md
- outputs/stage3_corrected/stage3_corrected_summary.md

Synthetic domain shift was diagnosed:
- outputs/stage6b/stage6b_diagnostic_report.md
- outputs/stage6b/feature_distribution_by_image.csv
```

If no evidence exists, write:

```text
missing_evidence: needs follow-up
```

Do not invent evidence.

---

## 10. Standard Codex Prompt For Each Stage

Use this prompt at the start of every new stage:

```text
You are continuing a paper reproduction project with ARA trace requirements.

Before writing code, read:
- ara/SPEC.md
- ara/TASK_GRAPH.yaml
- ara/CLAIMS.md
- ara/EVIDENCE.md
- ara/EXPLORATION_LOG.md
- ara/REPRODUCTION_TRACE.md if it exists
- ara/FAILURE_REGISTRY.md if it exists

For this stage:
1. State the goal.
2. State exact inputs.
3. State exact outputs.
4. State what will not be done.
5. Implement only the requested stage.
6. Run tests and commands.
7. Do not fabricate missing results.
8. If anything fails, record it instead of hiding it.
9. Update:
   - ara/EXPLORATION_LOG.md
   - ara/EVIDENCE.md
   - ara/CLAIMS.md
   - ara/TASK_GRAPH.yaml
   - relevant ara/SKILLS/*/SKILL.md
10. If a failure or negative result occurs, update:
   - ara/FAILURE_REGISTRY.md
   - ara/failure_registry.csv
   - ara/REPRODUCTION_TRACE.md

At the end, report:
- generated files
- validation commands
- current valid outputs
- invalidated outputs
- next recommended stage
- claims allowed
- claims forbidden
```

---

## 11. Standard Prompt For Failure Registration

Use this when a failure appears:

```text
Do not continue the next experimental stage yet.

Register the current failure as an ARA trace event.

Please update:
- ara/FAILURE_REGISTRY.md
- ara/failure_registry.csv
- ara/EXPLORATION_LOG.md
- ara/EVIDENCE.md
- ara/CLAIMS.md
- ara/TASK_GRAPH.yaml
- relevant ara/SKILLS/*/SKILL.md

Record:
1. failure_id
2. stage
3. symptom
4. root_cause if known
5. how_detected
6. affected_outputs
7. fix_or_decision
8. evidence_files
9. current status
10. whether outputs are invalidated, superseded, or retained as negative evidence

Do not delete the failed outputs unless explicitly instructed.
Mark them as invalidated or retained_as_negative_result.
```

---

## 12. Standard Prompt For End-of-Phase Report

Use this before sending results to an advisor:

```text
Generate a stage report and ARA submission checklist.

Do not run new experiments.
Do not change metrics.
Do not delete failures.

Create or update:
- reports/stage_report.md
- reports/stage_report_short.md
- reports/SUBMISSION_CHECKLIST.md
- ara/REPRODUCTION_TRACE.md
- ara/FAILURE_REGISTRY.md
- ara/failure_registry.csv
- ara/CLAIMS.md
- ara/EVIDENCE.md

The report must include:
1. Background
2. Reproduction scope
3. Data boundary
4. Method chain
5. Key results
6. Failure and correction records
7. Can claim
8. Cannot claim
9. ARA trace / evidence / skills
10. Next work

Also check for prohibited overclaims:
- real defect recognition
- original-paper F1 reproduction
- synthetic label as ground truth
- unverified dataset content
- automated experiment system if not implemented
```

---

## 13. Minimal Submission Package

Advisor-facing:

```text
reports/stage_report_short.md
reports/stage_report.md
reports/SUBMISSION_CHECKLIST.md
```

Internal ARA trace:

```text
ara/REPRODUCTION_TRACE.md
ara/FAILURE_REGISTRY.md
ara/failure_registry.csv
ara/EVIDENCE.md
ara/CLAIMS.md
ara/TASK_GRAPH.yaml
ara/SKILLS/
```

---

## 14. Success Criteria

This skill is successful when:

```text
The reproduction can be replayed stage by stage.
Invalidated outputs are clearly marked.
Failures are preserved, not erased.
Every claim has evidence.
Synthetic / weak / real labels are separated.
A future agent can understand why the route changed.
A future agent can continue from the current valid pipeline.
```

---

## 15. Common Failure Modes and Fixes

### Failure Mode 1: Agent only writes code, not trace

Fix:

```text
Stop the stage and require ARA updates before continuing.
```

### Failure Mode 2: Failed output gets overwritten

Fix:

```text
Move new outputs to a corrected directory.
Mark old outputs invalidated, not deleted.
```

### Failure Mode 3: Synthetic labels are described as real labels

Fix:

```text
Update CLAIMS.md immediately.
Add label_source to all label files.
```

### Failure Mode 4: Negative results are omitted from report

Fix:

```text
Add a Failure and Correction section.
Register the result in FAILURE_REGISTRY.md.
```

### Failure Mode 5: A later stage uses invalidated outputs

Fix:

```text
Update TASK_GRAPH.yaml.
Update REPRODUCTION_TRACE.md.
Require scripts to read only current valid input paths.
```

---

## 16. Final Rule

Do not treat ARA trace as documentation after the fact.

Treat it as part of the experiment.

A stage is not complete until code, outputs, evidence, claims, and failure records are all updated.
