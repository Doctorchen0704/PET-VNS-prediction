# PET-VNS statistical analysis

**Release author** Aobo Chen  
**Code release** 1.2.0

These scripts reproduce the statistical analyses for *Preoperative regional fluorodeoxyglucose uptake improves prediction of vagus nerve stimulation response in drug-resistant epilepsy*. The release covers regional regression, scanner-blocked maxT, paired PET and T1w comparisons, nested prediction, atlas and composite omissions, and sensitivity analyses.

## Install and check

Use Python 3.11 on macOS or Linux in a UTF-8 environment. The pinned dependencies were verified on Intel macOS with Python 3.11.13. Keep Python assertions enabled. The source tree retains the original directory names for compatibility with the frozen inputs.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py smoke
~~~

The smoke test uses generated data. It checks scanner-blocked permutations, the ordering of adjusted and unadjusted P values, and numerical ties. Run `python reproduce.py --help` for command options.

## Prepare the study inputs

Cohort measurements, frozen splits, and participant-level fit records are available separately through the manuscript's data-access process. The analysis starts from the frozen statistical input tables, including FreeSurfer-derived measurements.

Prepare a new private working directory outside the release checkout and the authorized input project. The input project has `PET-VNS_manuscript` and `代码` at its root. The preparation command copies only the selected input files and the analysis source. The file paths are listed under `REQUIRED`, `OPTIONAL`, and `CACHED` in [reproduce.py](reproduce.py).

~~~sh
work=/private/path/pet-vns-analysis
python reproduce.py prepare --input-project /private/path/authorized-study-project --workspace "$work" --cached-fits
~~~

Use `--cached-fits` to reproduce reporting from available archived model fits. Omit it to start with the frozen inputs and fit models again. Keep this working directory and participant-level output with the authorized study files.

## Regional analyses

~~~sh
python reproduce.py run regional --workspace "$work"
python reproduce.py run diagnosis --workspace "$work"
python reproduce.py run matched-anatomy --workspace "$work"
python reproduce.py run whole-brain-regional --workspace "$work"
~~~

`regional` runs 1,000,000 permutations for the nine reported regional families, including the primary six regions, the 41-region atlas, and the separate 25-nucleus uptake and volume families. It writes CSV summaries to `reports/regional`. `diagnosis` runs the separate diagnostic interaction, `matched-anatomy` uses paired patient resampling, and `whole-brain-regional` runs the six tests with 99,999 permutations. These four commands accept `--out`. Resume a regional run with the same inputs, settings, and destination.

## Prediction and sensitivity analyses

In a workspace prepared without archived fits, fit CT and CPT first. Skip the first two commands when the archived fits are present. The `prediction` command fits or reads the atlas core, reports the four-model comparison, and refits the three six-region omission models.

~~~sh
python reproduce.py run fit-ct --workspace "$work"
python reproduce.py run fit-cpt --workspace "$work"
python reproduce.py run prediction --workspace "$work"
python reproduce.py run atlas --workspace "$work"
~~~

`atlas` includes all 41 leave-one-region-out comparisons. Use `--atlas-stage core` for the four core models. After generating the four-model results, or when the archived predictions are present, run the following analyses.

~~~sh
python reproduce.py run scanners --workspace "$work"
python reproduce.py run whole-brain-prediction --workspace "$work"
python reproduce.py run scanner-subset --workspace "$work"
python reproduce.py run stability --workspace "$work"
~~~

`scanner-subset` uses the PET-only summary and GE 3T fits available through `--cached-fits`. To refit the GE 3T models, use `--subset-stage prepare`, then `--subset-stage CT` and `--subset-stage CPT`, followed by `--subset-stage report` with the PET-only summary in place. For PET-only refits, see the `fit` and `summarize` commands of `run_four_models.py` in the source tree's `scanner_adjusted_four_models` directory. `stability` uses the frozen development draws and archived Clinical probabilities for a numerical check.

CT is Clinical + T1w. CPT is Clinical + regional PET + T1w. Prediction intervals are conditional on the fixed held-out predictions. In the Intel macOS refit, floating-point ties changed two repeat-specific AUCs for the Clinical model by 0.00125 in opposite directions. The mean repeat AUC and the reported aggregate performance and paired intervals matched the archived analysis.

## AI assistance

Codex (OpenAI) assisted with coding. The author takes full responsibility for the code.

## Citation and license

See [CITATION.cff](CITATION.cff) for the software citation. The numerical kernel derives from the PET-VNS-prediction project (version 1.1.0, commit `5acf224`). See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
