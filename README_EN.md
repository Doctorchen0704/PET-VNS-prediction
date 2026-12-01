# PET–VNS prediction

[Statistical analysis v1.2.0](statistics/README.md) · [Code snapshot cited in the submitted manuscript (v1.1.0, `5acf224`)](https://github.com/Doctorchen0704/PET-VNS-prediction/tree/5acf2247f6fc1a48ee813d6d9bb5ad580aafd184)

The statistical analysis starts from frozen study tables. Installation, a synthetic-data check and commands for the regional, predictive and sensitivity analyses are in the [statistics guide](statistics/README.md). The release is distributed as supplied by Aobo Chen; see its [citation](statistics/CITATION.cff), [license](statistics/LICENSE) and [file checksums](statistics/SHA256SUMS.txt). Participant-level input data, outcomes and fitted predictions are not distributed here.

## Imaging and figures

1. [DICOM to BIDS](STEP01_dicom2bids/) → [T1 segmentation](STEP02_T1_segmentation/) → [PET–T1 registration](STEP03_PET_T1_registration/).
2. [Extract regional features](STEP04_feature_extraction/) and [assemble the clinical and imaging inputs](STEP05_clinical_data_assembly/).
3. For the current statistics use [v1.2.0](statistics/README.md) and its specified input layout. For the historical workflow use the [cited snapshot](https://github.com/Doctorchen0704/PET-VNS-prediction/tree/5acf2247f6fc1a48ee813d6d9bb5ad580aafd184).
4. [Spatial pattern and atlas analyses](STEP09_spatial_pattern_and_atlas/) and [table and figure scripts](STEP10_tables_and_figures/) remain available. The original renderers expect the saved outputs documented for those scripts; the statistical release does not replace them.

See the [environment notes](environment/), the [third-party notices](THIRD_PARTY_NOTICES.md) and the [release history](CHANGELOG.md).
