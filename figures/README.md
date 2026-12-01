# Paper figures and source data

This directory contains the seven main-text figures and two appendix figures supplied by the author. The JPEG files are copied directly from the supplied exports, preserving their original bytes, pixel dimensions and resolution. File identities and metadata are listed in [INDEX.json](INDEX.json).

| Figure | Contents |
| --- | --- |
| Fig. 1 | [Overview of feature-object-assisted CAD/CAE tasks](fig1.jpg) |
| Fig. 2 | [Base bodies and engineering feature taxonomy](fig2.jpg) |
| Fig. 3 | [BiRel-FO recognition architecture](fig3.jpg) |
| Fig. 4 | [R/Q training and validation loss histories](fig4.jpg) |
| Fig. 5 | [Feature recognition and language planning workflow](fig5.jpg) |
| Fig. 6 | [Thirteen engineering parts](fig6.jpg) |
| Fig. 7 | [CAD editing and CAE application examples](fig7.jpg) |
| Fig. A.1 | [Six CAD editing examples](fig_a1.jpg) |
| Fig. A.2 | [Seven CAE modeling and analysis examples](fig_a2.jpg) |

## Training curves

[Fig. 4](fig4.jpg) shows the R/Q training and validation losses. Its numerical source is [fig4_data.csv](../data/training_curves/fig4_data.csv); the [panel mapping](../data/training_curves/fig4_panel_mapping.json) and six original JSON histories are provided in the same data directory. Run `python export_training_data.py` from the repository root to export all 287 recorded epochs to `results/reproduced/fig4_data.csv`.

| Panels | Branch | Display seeds | Random seeds | Recorded epochs |
| --- | --- | --- | --- | --- |
| a, b, c | R | 1, 2, 3 | 20260720, 20260719, 20260718 | 56, 56, 30 |
| d, e, f | Q | 1, 2, 3 | 20260720, 20260719, 20260718 | 33, 56, 56 |

The corresponding experimental data and execution records are indexed in [Paper results](../docs/PAPER_RESULTS.md).
