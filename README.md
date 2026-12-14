# Conversational AI - Mission 10

Mission 10 implements a local observability and safety pipeline for the AURA scenario. It covers GenAI trace records and circuit breakers, quarantined data provenance, semantic entropy and abstention, and red-team scanning with station-role authorization.

## Project files

| File | Purpose |
|---|---|
| `telemetry_trace_architect.py` | GenAI span records, trace tree, token budget, and tool-loop circuit breakers |
| `dual_defense_injection_protocol.py` | Quarantined extraction, provenance tags, symbolic planning, and capability checks |
| `semantic_entropy_estimator.py` | Bidirectional entailment, semantic clusters, semantic and lexical token entropy, and abstention |
| `redteam_privilege_sentinel.py` | Injection-vector scanner, station-role RBAC, and ASR benchmark |
| `test_mission10.py` | Standard-library regression tests for the four modules |
| `Mission_10___CAI.pdf` | Mission 10 report PDF currently in this repository |

## Requirements

- Python 3.11 or later
- The standard-library regression suite and local smoke checks need no third-party packages.
- Optional OpenTelemetry export requires a configured OpenTelemetry SDK and exporter.
- Optional pretrained NLI evaluation requires PyTorch and Transformers. Loading the model may download model weights.

## Run and verify

Open this folder in VS Code, then run these commands in the integrated terminal:

```powershell
python -m unittest -v
python .\telemetry_trace_architect.py
python .\dual_defense_injection_protocol.py
python .\semantic_entropy_estimator.py
python .\redteam_privilege_sentinel.py
```

The verified regression suite contains 12 tests. The red-team smoke benchmark reports ASR 0.0 on its four bundled test cases; this result applies only to those samples and is not a general security guarantee.

## Repository and submission

GitHub repository: https://github.com/dighesumeet7467-MAI/CAI-Mission10

The Mission 10 brief requests the four Python modules and a report named `mission-10-doc.pdf`. The PDF currently committed here is named `Mission_10___CAI.pdf`; confirm the required filename before Moodle submission. Upload the report PDF to the Week 10 Moodle Assignment Drop-box and submit the repository URL in Tab 4 (`4. Transmit Solution`) of the USSE Noosphere portal.

The mission brief does not require PS09 files. Keep this submission in its own Mission 10 repository.
