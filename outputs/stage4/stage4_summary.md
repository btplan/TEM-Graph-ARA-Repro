# Stage 4 Graph Sample Extraction Summary

## Scope
This stage reproduces graph sample extraction from corrected Delaunay atom
graphs in outputs/stage3_corrected only.

## Method
- Each graph sample is centered on one atom graph node.
- The configured hop radius is hop=2.
- Node features are 3x3 grayscale image patches flattened into 9D vectors and
  normalized to 0-1.
- Sample coordinates are normalized relative to the center node by
  median_nn_distance.
- Current label policy is label=unknown and label_source=none.

## Label Boundary
- There are no normal / defect / vacancy labels in this stage.
- main_train_candidate indicates graph/image suitability for first-round
  training, not a class label.
- QA-only graphs are retained for visualization, failure cases, and later
  extension, but are not the default first main training set.
- graph_samples.pkl is the input for later synthetic labels, weak labels, and
  EGNN experiments.

## Results
- total_samples: 958
- main_train_candidate_samples: 834
- mean_hop2_sample_nodes: 15.528184
- mean_hop2_sample_edges: 32.540710
- graph_samples_pkl: outputs/stage4/graph_samples/graph_samples.pkl
- graph_samples_meta_csv: outputs/stage4/graph_samples/graph_samples_meta.csv
- graph_samples_summary_csv: outputs/stage4/graph_samples_summary.csv
- graph_sample_examples_html: outputs/stage4/graph_sample_examples.html
- graph_sample_examples_png_status: written

## Per-Image Summary
| image_id | n_samples | main_samples | mean_nodes | mean_edges | status | train_candidate |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 14167 | 113 | 113 | 16.628319 | 35.628319 | pass | true |
| 13231 | 256 | 256 | 17.421875 | 37.421875 | pass | true |
| 14113 | 128 | 128 | 16.843750 | 36.101562 | pass | true |
| 08092 | 0 | 0 | 0.000000 | 0.000000 | pass | false |
| 13411 | 196 | 196 | 16.846939 | 35.897959 | pass | true |
| 13987 | 98 | 98 | 16.551020 | 35.551020 | pass | true |
| 04726 | 21 | 0 | 11.952381 | 23.809524 | small_graph | false |
| 00748 | 8 | 0 | 7.500000 | 13.500000 | very_small_graph | false |
| 00298 | 22 | 0 | 6.818182 | 5.818182 | small_graph | false |
| 08281 | 43 | 43 | 13.790698 | 28.325581 | pass | true |
| 13825 | 59 | 0 | 4.389831 | 3.389831 | pass | false |
| 06958 | 14 | 0 | 10.285714 | 19.500000 | small_graph | false |

## Guardrails
This stage did not generate weak labels, EGNN code, ResNet code, metrics, model
checkpoints, or training outputs.
