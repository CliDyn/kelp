# The figure contract: panels, titles, axis labels, the stamp

- **Figure contract (defaults for a publication or presentation figure; an exploratory
  look for the owner keeps only the checks — denominator, sign, labels):** one claim
  per figure; panel arithmetic first — decades × bands must equal the requested
  count (4 × 2 = 8, not 6); a POOLED dimension ("all seasons") is not a facet
  (1 decade × 2 bands, all seasons pooled = 2 panels); make ONE cut, name it in the PLAN and in the filename;
  every compared panel shares projection, extent, norm and colourbar; the panel
  title is written in the CODE (a title described in the plan and absent from the
  script reaches the report without its denominator) and carries the fields that
  apply — always the denominator (released / surviving for a +N-yr snapshot, released /
  shown for tracks) and data through / PARTIAL; season, band and τ when the figure has
  them. A snapshot panel:
  ```python
  ax.set_title(f"{season} · {band_m[0]}–{band_m[1]} m · τ = +{tau_yr} yr · "
               f"released {n_released:,} / surviving {n_surviving:,} · data through {data_through}{' — PARTIAL' if partial else ''}")
  ```
  (released N / surviving N — a +N-yr snapshot is survivors-only, so two
  similar-looking panels can hide a 60 % loss); gates/regions labelled on the map. A run fact
  the owner did not give (particles released, record interval, event definition) is read from
  the store or the run's files, or stamped `NOT GIVEN` in the caption; it never gates the final
  render. `data_through` from the store: `ds["time"][-1].dt.strftime("%Y-%m-%d").item()` (output
  format 2 decodes `time` to dates in the forcing's calendar; ages and intervals in seconds need
  `decode_times=False`); `units = "seconds"` has no dates — the forcing's first raw timestamp +
  seconds, or `NOT GIVEN`. A format-1 store (no `kelp_output_format`) has no epoch either, and its
  `time` is seconds only when the run interpolated in time (global attribute `temporal_interp = 1`);
  a DISCRETE format-1 run stores the forcing RECORD INDEX of the step's start — the date is the
  forcing's timestamp at that index (kelp-analysis `references/output-arrays.md`), else `NOT GIVEN`. Avoid
  in a figure that compares panels: averaging seasons without saying so, tiny decade×τ
  grids as a headline, grey spaghetti, normalise-to-own-max (an exploratory look the
  owner asked for may use its own scales, labelled as such). An AXIS LABEL is the quantity
  and its unit only; the kind of a time axis (release or event time) and the statistic's
  definition (first crossing, mean, sign convention, an age cut, partial decades) go once into
  the caption. An owner who asks for longer labels gets them:
  ```python
  ax.set_xlabel("year"); ax.set_ylabel("crossings per year")   # quantity + unit; axis kind and definitions → caption
  TOTAL_ON = "caption"   # caption | twin axis | own panel | component axis (only when the owner says SAME axis, or the total is the claim; say why)
  # "the total too / in the figure" → twin axis or own panel. The drawing branches on TOTAL_ON — no assert or raise pins one value.
  ```
  A pooled total drawn on the axis of its components squeezes them when it is several times
  larger — `TOTAL_ON` decides where it goes. A figure is a pure function of ONE named cache directory:
  stamp the cache path, the ENGINE commit that produced the data (run store attributes or
  ledger, never the clone that renders) and the render script's own commit with a dirty flag
  into the caption (`figure_helpers.write_caption` writes the stamp); commit the render script
  BEFORE the final render, and keep it next to the cache
  (`render_figs.py --cache-dir`), so the figure regenerates a year later.
