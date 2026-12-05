# Reproduce the numerical results and figures

Start with the [display source map](DISPLAY_SOURCES.md) to find a table or figure by its number. The [CSV inventory](DATA_INDEX.md) gives row counts for all 59 data files. The fit, the seed and the evaluation policy matter: the longer-budget checkpoints have 2,000 evaluation rounds per fit, whereas final evaluations have 20,000. The final return comparisons use the 20,000-round evaluations. The learning curves in Supplementary Figure S8 use the separate 2,000-round checkpoint evaluations. All reported times come from the first execution of each experiment.

| Directory | Contents |
| --- | --- |
| [data/exports](data/exports/) | Six primary CSV exports. They include all final results, the 19,200 checkpoint evaluations, diagnostic summaries and cells, and opening summaries and observations. Files are compressed losslessly with gzip. See the [evaluation field definitions](../docs/OUTPUTS.md) and [paired diagnostic definitions](../docs/NOTATION.md#paired-diagnostic-interpretation). |
| [data/primary](data/primary/) | All 16 primary analysis CSVs, including the measured runtime table used in the manuscript. |
| [data/followup](data/followup/) | All 27 secondary CSVs, including the complete seed estimates, training experience, opening probes, sensitivity comparisons and execution times. The three largest CSVs use gzip. |
| [tables](tables/) | Ten display datasets. Some include more rows or precision than the printed tables. The source map connects each printed display to its underlying files. |
| [figures](figures/) | All eight main figures and eight supplementary figures, each as a PNG and a vector PDF. Fifteen use experimental data; one is an illustration. |
| [records](records/) | Primary protocol, export and analysis manifests; the secondary task list, execution source hashes and completion record; both successful repeat reports; administrative redactions. The [random-stream guide](../docs/PROTOCOL.md#random-streams) identifies the parent used to reproduce each type of stream. |

From the repository root, use Python 3.12 to verify the execution sources, distributed files, and completion and repeat records. This command requires only the standard library:

```bash
python -m publication.verify
```

After installing the project, run the following command from the repository root with a new output directory. It writes ten numerical CSVs to `tables/` and all sixteen figures to `figures/` under that directory. [Installation instructions](../README.md#1-install-the-software)

```bash
python -m publication.render --output study_runs/redrawn
```

The files in [figures](figures/) use the layouts printed in the manuscript and supplement. Main Figures 1–4 and supplementary Figures S1–S5, S7, and S8 use revised panel dimensions or label spacing. The [plotting code](print_figures.py) draws them from the archived seed summaries. The original primary analysis layouts are available in the [frozen reference figures](../results/figures/).

For a byte-for-byte redraw of the distributed figures, we used Matplotlib 3.10.8, NumPy 2.3.5 and fontTools 4.61.1. The project installation pins Matplotlib and NumPy. To match the PDF font encoding, run `python -m pip install "fonttools==4.61.1"` in the rendering environment before running the command above.

Edit the main and appendix tables in `main.tex` in the manuscript package. Edit Tables S1–S16 in `supplement.tex` in the supplement package. To check a printed value, find its table number in the [numerical source map](DISPLAY_SOURCES.md).

`SHA256SUMS.txt` covers the distributed data, display tables, figures and records. The primary manifest hashes uncompressed CSVs. The secondary completion record hashes the files as issued on SeaWulf, including the compressed bytes for its three .csv.gz files. The public copy blanks only the Slurm account column in the primary final export and secondary timing CSV. The three public metadata files omit private paths, account names and report creation time where applicable. They keep the interpreter version, compiler and a SHA-256 fingerprint of its full build string. [public_metadata.json](records/public_metadata.json) records the two sets of hashes and the affected fields. All measured durations, seed IDs, scientific fields and task mappings remain intact. The public verifier checks the administrative transformations against the recorded digests and checks the scientific signature of the primary final export. It also matches all secondary task IDs across the plan, completion record and result table, and checks the recorded replay counts. It checks the 37 execution inputs listed in the primary protocol and the 19 additional files in [the secondary source record](records/secondary_source_hashes.json). For the presentation and verification files listed in [the output record](records/output_source_changes.json), the verifier checks the distributed bytes, restores the executed source in memory and checks its original digest. It also checks the original and distributed hashes of the primary figures. The additional execution hashes come from the source list used to reconstruct the recorded secondary plan ID. The command does not rerun simulations or compare unpublished model weights.

The [training code](../src/blackjack_rl/) and [secondary workflow](../followup/README.md) regenerate full run directories. The two SeaWulf executions matched under the recorded setup. Training on another CPU can yield different neural weights and returns even with the same seeds and package versions. Model weights are not part of the compact result download. The [frozen reference package](../results/README.md) provides the scientific reference used by the study workflow; the measured task times reported in the revised article are in this directory.
