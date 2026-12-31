# GTL2 notebooks

These notebooks use **only the fixed GTL library** (v0.2.0) in
`../guided_transfer_learning_library_2/src`. Each one checks this at the start
and stops with an error if the old library is loaded.

The library is not part of this public repo: copy the fixed version (v0.2.0, shared privately) to
`GTL2/guided_transfer_learning_library_2/`. The main pipeline (`gtl_fsdp/`) does not need it.

Do not `pip install guided_transfer_learning`: that is the old, buggy version.
If you installed it before, run `pip uninstall guided_transfer_learning`.

## Folder layout

```
GTL2/
├── .env                                  HF_TOKEN=...  (never commit this)
├── guided_transfer_learning_library_2/   fixed professor library (v0.2.0)
├── gtl_fsdp/  configs/  scripts/  tests/ FSDP2 version (many GPUs)
├── notebooks/                            you are here (one GPU)
├── guidance/                             guidance matrices (shared by notebooks and scripts)
├── outputs/                              scouts and results
└── docs/                                 paper, Adam graph, texts for the professor
```

## Run order

| # | Notebook | What it does | GPU |
|---|----------|--------------|-----|
| 1 | `GTL_bug_check_small_GPU.ipynb` | Shows the 3 bugs on a small model (SmolLM2-135M). Self-contained on purpose: it does not use the library, so it shows the bugs on their own. | 6 GB |
| 2 | `GTL_Scouts_V12_fixed.ipynb` | Trains the scouts in float32, then builds the guidance with the fixed library. Run it once per `SCOUT_INDEX`. Saves to `../guidance/Llama32_1B_guidance_v12.pt`. | 24 GB+ |
| 3 | `GTL_Llama32_fixed.ipynb` | Main experiment: with GTL, without GTL, random mask, old GTL (gradient). Uses `utils.py`. | 24 GB+ |
| 4 | `GTL_Adam_fix_experiment.ipynb` | Several data sizes and seeds: AdamW baseline vs AdamW + fixed GTL vs SGD + GTL. | 24 GB+ |

Set `QUICK_TEST = True` first in each notebook to check that it runs (a few minutes).
Then set it to `False` for the real run.

## Notebooks or scripts?

- Notebooks: one GPU, easy to read and change.
- `scripts/` + `gtl_fsdp/`: many GPUs with FSDP2 (see the main README).
- Both read and write the same `../guidance/` folder, so a guidance matrix made by one can be used by the other.

## What still needs to be done

1. **Remove the old library**: `pip uninstall guided_transfer_learning` in the venv.
2. **Run notebook 1** on the small GPU to see the bugs for yourself.
3. **Train all scouts** with notebook 2 (one run per `SCOUT_INDEX`), then build the guidance (last section).
4. **Run notebook 3 with 3 seeds** (`SEED = 0, 1, 2`). GTL only works if it beats
   *both* "Without GTL" and "Random mask" by more than the change between seeds.
5. **Run notebook 4** for the full table over data sizes.
6. **Send the professor** the text in `docs/` with the results.
7. **Decisions for the professor** (see `../guided_transfer_learning_library_2/CHANGES_AND_BUGS.md`):
   - Is the new "icy" formula what he meant? (old one kept as `icy_midrange`)
   - "warm" and "evaporating" code is unchanged: are they correct?
8. **Clean up**: delete the old `Desktop\GTL_FSDP` folder (GTL2 is a full copy of it).
9. **Security**: revoke the old HF token and put a new one in `.env`.
