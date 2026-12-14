# SuffixScan

Research code for **SuffixScan: Detecting AI-Written Endings in Human Text**. 

SuffixScan scores overlapping document endings and combines their evidence into a document score. The experiments study mixed text with a human opening and a model-generated continuation, and separately evaluate fully generated text from held-out generators. The main continuation experiments assume access to the generating model for token scoring. Mixed-text transfer to unknown generators was not evaluated.
  
## Contents

- `notebooks/study1.ipynb`: Study 1 generation, scoring and evaluation (original Step 7).
- `notebooks/study2.ipynb`: Study 2 on 2025 news and scientific sources (original Step 8).
- `notebooks/component_analysis.ipynb`: later crossed comparisons and source-document bootstrap (original Analysis 9).
- `notebooks/development/`: earlier Steps 1–6, retained as development history. These are not independent validation of the selected method.
- `src/`: unchanged shared modules and study modules extracted from the final analysis notebook.
- `archive/`: module versions extracted from each notebook, so earlier stages do not silently overwrite the final implementation.
- `evidence/`: selected numerical summaries and run configurations, without raw source texts or model caches.
- `CODE_PROVENANCE.json`: source notebook mapping, module hashes and preparation checks.

The code retains its historical `adaplus` names, detector labels and recorded protocol descriptions to preserve the versions used in the experiments. Those historical labels do not imply public preregistration. The component analysis was designed after the study outcomes and reuses their data.

## Running the work

Use the notebooks in Google Colab in this order: **Study 1 → Study 2 → component analysis**. The original notebook setup installs its pinned dependencies and writes the verified modules to `/content`. A GPU and access to the specified model checkpoints are required for generation and token scoring. Follow any model-provider access requirements through the provider; credentials are not included here.

The notebooks mount the user's Google Drive and expect the `MyDrive/adaplus/runs` directory. Study 2 reuses Study 1 outputs, and the component analysis discovers completed Step 7 and Step 8 runs under that directory. Preserve the complete run directories, including manifests, data identifiers, token statistics and per-text score caches. Review notebook configuration before starting a run: execution can use substantial GPU time and download model weights.

The component analysis needs no new text generation or model forward passes when the required saved token statistics and Binoculars terms are available. It fits detector parameters and evaluates the saved data on CPU. The small numerical summaries included in this repository are insufficient on their own to rerun that analysis; the full private caches remain in Drive.

The experiment modules in `src/` can be imported by research scripts, but this archive does not provide a standalone inference CLI or claim that the detector is suitable for deployment.

## Verification

Run `python prepare_release.py` to check notebook structure, extract module versions and verify the main code hashes against the recorded experiment versions. This command does not execute the experiments. Notebook outputs, execution counts, attachments and Colab metadata are omitted from the distribution.

The package was checked for Python syntax and code identity. Complete GPU experiments have not been rerun as part of preparing this repository. Hardware and dependency versions used in the recorded runs are available in the evidence manifests; these are recorded environments, not a guarantee of compatibility with every current runtime.

## Data and model access

The studies use RAID and the RealTimeData BBC News and arXiv collections associated with LatestEval. Raw third-party text, model weights and large intermediate caches are not redistributed in this code package. Obtain data and models from their original providers and follow their applicable terms. Data redistribution permissions have not been independently established by this packaging step.

## Attribution and licence status

This project builds on AdaDetectGPT, Fast-DetectGPT and Binoculars. The original scripts include source attributions and an AdaDetectGPT commit identifier. Preserve those attributions when reusing the code. No repository-wide licence has been assigned during packaging; author and third-party licensing decisions should be completed before a public release. Public visibility alone does not grant an open-source licence.

## Research interpretation

Thresholds target a nominal 1% false-positive level under the stated conformal assumptions. This is a marginal guarantee, not a guarantee that every calibration split or new population has a false-positive rate below 1%. The bootstrap recalibrates using source-document resampling, while keeping fitted detectors and split assignments fixed. Detector flags are not proof of authorship or misconduct.

## AI assistance

Claude assisted with coding and debugging. ChatGPT assisted with manuscript editing and repository preparation. The authors remain responsible for reviewing the code, analysis and manuscript.
