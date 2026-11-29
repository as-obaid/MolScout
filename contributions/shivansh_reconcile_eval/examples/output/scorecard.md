# Scorecard

Predictions are the accepted molecules. Exact compares full InChIKeys; stereo-blind compares their connectivity blocks. Brackets are 95% Wilson intervals.

| Paper | Truth | Accepted | Review | Abstained | Exact P | Exact R | Exact F1 | Blind P | Blind R | Blind F1 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| paper_a | 6 | 4 | 1 | 2 | 50.0 [15.0, 85.0] | 33.3 [9.7, 70.0] | 40.0 | 75.0 [30.1, 95.4] | 50.0 [18.8, 81.2] | 60.0 |
| paper_b | 3 | 1 | 2 | 1 | 100.0 [20.7, 100.0] | 33.3 [6.1, 79.2] | 50.0 | 100.0 [20.7, 100.0] | 33.3 [6.1, 79.2] | 50.0 |
| all | 9 | 5 | 3 | 3 | 60.0 [23.1, 88.2] | 33.3 [12.1, 64.6] | 42.9 | 80.0 [37.6, 96.4] | 44.4 [18.9, 73.3] | 57.1 |

Pooled paper-bootstrap intervals (10,000 resamples of the papers, seed 6630):

| Measure | Precision | Recall | F1 |
|:--|--:|--:|--:|
| Exact | [50.0, 100.0] | [33.3, 33.3] | [40.0, 50.0] |
| Stereo-blind | [75.0, 100.0] | [33.3, 50.0] | [50.0, 60.0] |

## Outcomes of the ground-truth molecules

| Paper | Found | Stereo differs | In review | Read but abstained | Never produced |
|:--|--:|--:|--:|--:|--:|
| paper_a | 2 | 1 | 1 | 1 | 1 |
| paper_b | 1 | 0 | 1 | 0 | 1 |
| all | 3 | 1 | 2 | 1 | 2 |
