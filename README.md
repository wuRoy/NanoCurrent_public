# NanoCurrent

Nanopore ionic-current signal analysis: detect single-molecule blockage events
in an electrophysiology recording and extract dwell-time kinetics.

When a molecule enters a nanopore it transiently blocks the ionic current.
`nanocurrent` turns a raw current recording into a table of these events and the
binding/unbinding rate constants that describe them. The package was developed
for **aldehyde sensing**; the worked example is `notebooks/C8_ald_analysis.ipynb`.

## Pipeline

```
read_abf ──▶ bessel_filter ──▶ assign_levels ──▶ annotate_events_with_baselines
   (.abf)     (low-pass)        (discretize to     (group events + measure the
                                 current levels)     baseline gap before each)
                                                          │
                                                          ▼
                  generate_kinetic_report ◀── normalize_events_by_baseline
                  (fit dwell times,            (current as I/I₀ per event)
                   k_on / k_off, K_eq/Kd)
```

## Installation

```bash
# 1. Create the environment
conda env create -f environment.yml
conda activate nanocurrent

# 2. Install the package (editable)
pip install -e .
```

Or, into an existing Python ≥ 3.10 environment:

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[learning]"    # experimental VAE module (torch + lightning)
pip install -e ".[notebooks]"   # to run the example notebook
```

## Quick start

```python
from nanocurrent import (
    read_abf, bessel_filter, assign_levels,
    annotate_events_with_baselines, normalize_events_by_baseline,
    generate_kinetic_report,
)
import pandas as pd

# 1. Load and low-pass filter the recording
current, voltage, sample_rate = read_abf("data/C8_diald_2.abf")
filtered = bessel_filter(current, sample_rate, cutoff_freq=25, filter_order=8)

# 2. Pick level centers from the current histogram (baseline listed first → index 0),
#    then discretize every sample to the nearest level.
levels = assign_levels(filtered, [-122, -120, -100])

# 3. Detect events and the baseline (open-pore) gap preceding each one
events = annotate_events_with_baselines(levels, baseline_value=0, sample_rate=sample_rate)
events_df = pd.DataFrame(events)
single = events_df[events_df["kind"] == "single"]

# 4. Normalize event current by its baseline (I/I₀)
normalized_df, _ = normalize_events_by_baseline(single, filtered)

# 5. Two-state dwell-time kinetics (OFF = baseline gaps, ON = event durations)
df_off = single[["baseline_ms"]].rename(columns={"baseline_ms": "dwell_time"}) / 1000
df_on  = single[["duration_ms"]].rename(columns={"duration_ms": "dwell_time"}) / 1000
generate_kinetic_report(df_off, df_on)
```

See `notebooks/C8_ald_analysis.ipynb` for the full annotated workflow, including
the plotting helpers (`plot_signal`, `plot_histogram`, `plot_event_scatter`).

## Public API

| Function | Module | Purpose |
| --- | --- | --- |
| `read_abf` | `nanocurrent.io` | Load current/voltage/sample-rate from an `.abf` file |
| `bessel_filter` | `nanocurrent.processing` | Zero-phase low-pass Bessel filter |
| `select_signal_by_time` | `nanocurrent.processing` | Slice a trace by time window |
| `assign_levels` | `nanocurrent.processing` | Discretize samples to the nearest current level |
| `separate_level_events` | `nanocurrent.processing` | Split spans into single/multi-level events |
| `annotate_events_with_baselines` | `nanocurrent.processing` | Detect events + preceding baseline gaps |
| `normalize_events_by_baseline` | `nanocurrent.processing` | Per-event `I/I₀` normalization |
| `generate_kinetic_report` | `nanocurrent.kinetics` | Fit dwell times, report `k_on`/`k_off`, `K_eq`/`Kd` |
| `plot_signal` | `nanocurrent.plotting` | Current trace with scale bars |
| `plot_histogram` | `nanocurrent.plotting` | Histogram (optionally log-x / normalized) |
| `plot_event_scatter` | `nanocurrent.plotting` | Event duration vs normalized current |

## Optional: VAE module

`nanocurrent.learning` contains an experimental 1D-convolutional variational
autoencoder for unsupervised embedding of event waveforms. It is **not** part of
the analysis pipeline above and requires the `learning` extras. Import its
submodules directly:

```python
from nanocurrent.learning.autoencoder import VAE, VAE_nn
from nanocurrent.learning.data import SignalDataset
from nanocurrent.learning.train import train_vae
```

## Note on data

The example recording `data/C8_diald_2.abf` is ~150 MB. `.abf` files are large;
if you add more recordings consider [Git LFS](https://git-lfs.com/) rather than
committing them directly.

## License

See [LICENSE](LICENSE).
