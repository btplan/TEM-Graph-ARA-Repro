# ara-reproduction-report

## Purpose
Document how to assemble final evidence, claims, figures, metrics, and report
for the engineering reproduction.

## Inputs
- ara/EXPLORATION_LOG.md
- ara/EVIDENCE/*
- ara/CLAIMS/*
- outputs from all stages

## Outputs
- final Markdown report
- figures and tables
- explicit limitations and failed attempts

## Rules
- Separate evidence from claims.
- State that this is engineering-level reproduction, not exact numerical
  reproduction.
- Do not hide failed runs or dependency fallbacks.


## Known Failure Modes and Fixes
- Failure mode: reports can overstate synthetic labels as real material labels.
- Fix: include a dedicated "cannot claim" section and cite ara/CLAIMS.md.
- Failure mode: invalidated outputs can be cited accidentally.
- Fix: maintain ara/REPRODUCTION_TRACE.md with valid and invalidated chains.
- Failure mode: negative results get lost across long multi-stage workflows.
- Fix: maintain ara/FAILURE_REGISTRY.md and ara/failure_registry.csv before
  writing advisor-facing reports.
- Failure mode: successful engineering metrics can be confused with original
  paper numerical reproduction.
- Fix: state engineering-level reproduction scope and original-data/source-code
  unavailability in every report.
