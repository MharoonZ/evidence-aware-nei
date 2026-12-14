// The ten delivery modules and the eleven pipeline stages they cover.
export const modules = [
 {id:'M01',name:'SciFact data management',status:'implemented',maps:'P01 / FR-01',description:'Import real public records, normalize labels, preserve source IDs, browse and filter claim–evidence pairs.'},
 {id:'M02',name:'Grouped preparation & easy NEI',status:'implemented',maps:'P02–P03 / FR-02–03',description:'Group claims by shared citations and duplicate text, save four split manifests, construct seeded unrelated evidence.'},
 {id:'M03',name:'CPU baseline training',status:'implemented',maps:'P07 / FR-06',description:'Train TF-IDF and logistic regression, select C on model-validation only, save Python and portable model artifacts.'},
 {id:'M04',name:'Verification workbench & score export',status:'implemented',maps:'P08 / FR-07',description:'Run model inference in the workbench, keep prediction history, and export raw scores with labels and IDs for the calibration set and both final tests.'},
 {id:'M05',name:'Hard NEI selection & human review',status:'implemented',maps:'P04–P05 / FR-04',description:'Select related non-rationale candidates, record two independent human reviews per candidate, and accept only candidates both reviewers judge insufficient.'},
 {id:'M06',name:'Matched final-test freezing',status:'implemented',maps:'P06 / FR-05',description:'Freeze easy and hard tests with identical SUPPORT/REFUTE rows and matched NEI claim IDs after isolation checks.'},
 {id:'M07',name:'Temperature calibration',status:'implemented',maps:'P09 / FR-08',description:'Fit one positive temperature on the easy calibration scores and apply it unchanged to both tests.'},
 {id:'M08',name:'Shift evaluation',status:'implemented',maps:'P10 / FR-09',description:'Compare NEI-F1, Macro-F1, 10-bin ECE and multiclass Brier score on the matched tests before and after calibration.'},
 {id:'M09',name:'Confidence & error analysis',status:'implemented',maps:'P10 / FR-10',description:'Generate reliability diagrams, confidence histograms and a traceable hard-NEI error table.'},
 {id:'M10',name:'Reproducibility & research release',status:'implemented',maps:'P11 / FR-11',description:'Verify the evaluation replay within 0.000001, test checkpoint recovery, scan and assemble the research package.'}
];
export const stages = [
 {id:'P01',name:'Import and normalise SciFact',module:'M01'},
 {id:'P02',name:'Grouped data splits',module:'M02'},
 {id:'P03',name:'Easy NEI generation',module:'M02'},
 {id:'P04',name:'Hard NEI candidate selection',module:'M05'},
 {id:'P05',name:'Hard NEI human review',module:'M05'},
 {id:'P06',name:'Matched test freezing',module:'M06'},
 {id:'P07',name:'Baseline training',module:'M03'},
 {id:'P08',name:'Score export',module:'M04'},
 {id:'P09',name:'Temperature calibration',module:'M07'},
 {id:'P10',name:'Evaluation and error analysis',module:'M08–M09'},
 {id:'P11',name:'Reproduction check and research package',module:'M10'}
];
