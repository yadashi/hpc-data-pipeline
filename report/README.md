# Project report and presentation

Both documents are generated from the data, so they stay in step with new results.

```bash
.venv/bin/python report/build_report.py
```

Outputs in `report/output/`:
- `HPC_Data_Pipeline_Presentation.pptx` — 20 slides (objective, lecture concepts, flow diagram, machines, per-machine findings, consolidated findings, trade-offs, limitations, conclusions; speaker notes on each slide)
- `HPC_Data_Pipeline_Report.docx` — full written report with the same figures and tables
- `figures/` — every diagram and chart as PNG

What feeds it:
| Source | Used for |
| --- | --- |
| `results/benchmark_final.csv` | Apple M1 results (read live: new runs show up on rebuild; "pending" cells fill in) |
| `results/preprocessing_profile/stage_costs.csv` | Per-stage cost chart on the caching slide, once `src/profile_preprocessing.py` has run |
| `report/data/intel_xpu_ashish.csv` | Ashish's Intel Arc 140T (XPU) runs |
| `report/data/a100_rajesh_sweep.csv`, `a100_progression.csv` | Rajesh's A100 runs |
| `report/data/machines.csv` | Machines slide and table |

To add a teammate's new numbers, add rows to the matching CSV in `report/data/` and rebuild.
Slide wording lives in `build_report.py` (`build_deck`, `build_report`); figures in `figures.py`; computed numbers in `team_data.py`.
