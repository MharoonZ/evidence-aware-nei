# Public dataset attribution

This package contains public SciFact claim/evidence annotations and corpus material, with document IDs, titles and sentence indices retained.

- Dataset: SciFact, by David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan and Hannaneh Hajishirzi, *Fact or Fiction: Verifying Scientific Claims*, 2020.
- Official source: https://github.com/allenai/scifact
- Dataset release: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
- Official license statement: https://github.com/allenai/scifact/blob/master/LICENSE.md
- Claims and evidence annotations: Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/
- Abstract corpus: Semantic Scholar S2ORC, Open Data Commons Attribution License 1.0, https://opendatacommons.org/licenses/by/1-0/
- S2ORC: https://github.com/allenai/s2orc

Modifications for this project: public train/dev claims were pooled; CONTRADICT was renamed REFUTE; the first annotated rationale per evidence document was selected; unrelated easy-NEI examples were created; related hard-NEI candidate passages were selected from cited abstracts outside the annotated rationale sentences, for acceptance by two human reviewers; citation-connected claim groups and four project-specific splits were generated. Public files in data/raw are unchanged and their SHA-256 hashes are recorded in artifacts/training-summary.json and data/stages/p01-import-report.json. No official hidden test labels are included.

Source abstracts and annotations are third-party research material; this project does not imply endorsement by the dataset authors. Dataset licenses apply to the corresponding data files independently of the newly created application code.
