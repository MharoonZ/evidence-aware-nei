"""The eleven batch stages, in execution order."""
from . import (p01_import, p02_splits, p03_easy_nei, p04_hard_candidates, p05_review, p06_freeze,
               p07_train, p08_score, p09_calibrate, p10_evaluate, p11_release)

STAGES = [p01_import, p02_splits, p03_easy_nei, p04_hard_candidates, p05_review, p06_freeze,
          p07_train, p08_score, p09_calibrate, p10_evaluate, p11_release]
