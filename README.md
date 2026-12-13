# GNSS Signal Monitoring System

> This README was written by AI (OpenAI Codex).

Vladimir Șontea's capstone project (NetID: `vs3006`), based on [a label-free GNSS detection framework](https://doi.org/10.1109/LCOMM.2026.3670467).

Supports spoofing experiments on **YUMCD** and **TEXBAT DS2, DS3, and DS7**.

- Builds normalized `32 × 6` GNSS feature tensors.
- Trains a CNN autoencoder and Gaussian mixture model on unlabeled training tensors.
- Clusters test tensors and obtains LLM assessments of spoofing risk.
- Fuses statistical and semantic scores into per-sample risks and `normal`/`abnormal` decisions.
- Evaluates accuracy, precision, recall, F1, ROC AUC, and confusion matrices.

Ground-truth labels are used only for evaluation. Final decisions are currently produced for the test split.

**Run — PowerShell, from the repository root**

Fill all fields in `config.ini` following [the example](config.ini_example), including OpenAI and Earthdata credentials. For YUMCD, download [`1221`](https://data.mendeley.com/datasets/nxk9r22wd6/1) into `YUMCD_data_path`.

Set up the environment:

```powershell
python launch.py
```

Then choose a pipeline:

```powershell
.\.venv\Scripts\python.exe -m invoke runPipelineWithYUMCD
# or
.\.venv\Scripts\python.exe -m invoke runPipelineWithTEXBAT
```

TEXBAT inputs use bundled samples or automatic downloads. Each pipeline trains and clusters once, then repeats semantic inference and fusion ten times with GPT-4o at temperature 0.2. Runs replace generated tensors and working pipeline outputs; repeated-inference archives are retained.

**Outputs:** final decisions from the latest repeat in `outputs/fusion/fused_results.jsonl` (default location). Plain JSON records append to `YUMCD/YUMCD_results.jsonl` and `TEXBAT/TEXBAT_results.jsonl`: ten run records and one summary per experiment, including accuracy, AUC, precision, recall, F1, AUC mean/std, and MeanStd(score), with LLM-only comparisons. Rates use [0, 1]; undefined metrics are `null`. Run metadata supports combining experiments later. Prompts, fixed inputs, per-run outputs, and summaries are archived under `outputs/semantic_repeats/`.
