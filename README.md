# HAR revision experiments

Reproducibility archive for **Multi-Scale CNN-Transformer Fusion with Gyroscope Integration for Human Activity Recognition**.

## Notebooks and completed experiments

[Open the nine Colab CUDA notebooks](revision_training/colab_cuda/README.md). Nine configurations × seeds 42, 43, 44 = **27 completed training runs**. Maximum 100 epochs, batch 128, validation-selected checkpoint and early-stopping patience 15. The training runner and embedded notebook sources are unchanged from the completed experiment (SHA256 `2cfed32c7c9f2400849934acce1ae0213e28166ef11641bcdbc02505dedc3f0a`).

- `revision_training/`: models, preprocessing, training, nine output-free rerunnable notebooks and tests.
- `received_results/`: all 27 original configurations, epoch histories, environments and completion records.
- `test_evaluation_cpu_v1/`: all 27 held-out predictions and metrics, frozen analysis plan, three-seed summaries and eight paired statistical comparisons.
- `analyze_heldout_clusters.py`: participant-block permutations, cluster bootstrap and Holm correction.
- `recovery/`: notebook used to recover the interrupted full-six-channel seed-44 run.
- `verification/`: original checkpoint verification report. **Checkpoints are not bundled**; their hashes are recorded. Raw/prepared sensor arrays remain in the attributed upstream data release.

The notebooks retain the original verified prepared-data URLs and SHA checks, avoiding changes to the experiment. [Prepared-data release and attribution](https://github.com/faruuu-19/Multi-Scale-CNN-Transformer-Fusion-with-Gyroscope-Integration-for-Human-Activity-Recognition/releases/tag/har-original-scope-v2). WISDM: Gary Weiss (2019), DOI 10.24432/C5HK59. UCI-HAR: Reyes-Ortiz et al. (2013), DOI 10.24432/C54S4K. Both datasets are CC BY 4.0. See training documentation for transformations and baseline assumptions. No exact reproduction of an external paper's score is claimed.

## Reproduce analysis without training

```bash
python -m pip install -r requirements.txt
python analyze_heldout_clusters.py
python verify_published_results.py
```

Analysis uses the included saved predictions, not new training. Training used Colab CUDA; held-out inference used CPU. `evaluate_frozen_checkpoints.py` records the original inference procedure and additionally requires the original checkpoints and prepared arrays at its documented paths. `verify_review_results.py` likewise checks original checkpoint files and requires them. The standalone verifier below works with the published archive.

WISDM raw chronological blocks are assigned 64/16/20 before 200-sample windows at stride 50; cross-boundary windows are discarded and normalization uses training data. Evaluation retains the same participants and recordings; it does **not** establish unseen-person/session generalization. UCI-HAR retains its official subject-disjoint test partition and is trained separately, not transferred. Statistical conclusions condition on three fitted models; failure to reject is not equivalence.

## Held-out accuracy (%)

| Dataset | Configuration | Seed | Test accuracy |
|---|---|---:|---:|
| uci | full6 | 42 | 94.0618 |
| uci | full6 | 43 | 93.3492 |
| uci | full6 | 44 | 93.4849 |
| wisdm | baseline3 | 42 | 70.2868 |
| wisdm | baseline3 | 43 | 69.5475 |
| wisdm | baseline3 | 44 | 71.3193 |
| wisdm | full3 | 42 | 79.6558 |
| wisdm | full3 | 43 | 78.7253 |
| wisdm | full3 | 44 | 80.0127 |
| wisdm | full6 | 42 | 82.9955 |
| wisdm | full6 | 43 | 82.8553 |
| wisdm | full6 | 44 | 83.2887 |
| wisdm | mean_pool | 42 | 80.0127 |
| wisdm | mean_pool | 43 | 79.6176 |
| wisdm | mean_pool | 44 | 79.8598 |
| wisdm | no_cnn | 42 | 70.2868 |
| wisdm | no_cnn | 43 | 71.9184 |
| wisdm | no_cnn | 44 | 70.1211 |
| wisdm | no_outer_skip | 42 | 80.1147 |
| wisdm | no_outer_skip | 43 | 80.0892 |
| wisdm | no_outer_skip | 44 | 79.7196 |
| wisdm | no_se | 42 | 80.2422 |
| wisdm | no_se | 43 | 80.4079 |
| wisdm | no_se | 44 | 79.1842 |
| wisdm | single_scale | 42 | 79.1842 |
| wisdm | single_scale | 43 | 79.0822 |
| wisdm | single_scale | 44 | 79.3244 |

See `test_evaluation_cpu_v1/statistical_analysis.json` for means, sample SD, confidence intervals and adjusted p-values. WISDM full-six-channel accuracy is 83.05 ± 0.22%; matched baseline 70.38 ± 0.89%. UCI-HAR accuracy is 93.63 ± 0.38%.

The archive contains scientific code and public-dataset results, not manuscript drafts, private correspondence or credentials. No license is added to original author code without an author license decision; dataset licensing is stated separately above.
