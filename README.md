# CrossHazard code

Code for the paper "How Far Does Damage Knowledge Travel? Diagnosing and Narrowing the Cross-Hazard Generalization Gap for Building Damage Assessment on xBD" (resubmitted to the IEEE Open Journal of the Computer Society, December 2026).

Every number in the paper comes from the two experiment scripts in this folder, run on patches made by the data preparation script. The first script produced the main run. The second script added checks and extra experiments; it loads the first one without changing it.

## Files

| File | Version | What it does |
| --- | --- | --- |
| `crosshazard_all_in_one.py` | rev2.4-2026-12-01 | Main script. Builds the image-level train/test split and runs every experiment of the main run with seeds 42, 123 and 456, then computes all statistics, tables and figures. |
| `crosshazard_addon.py` | addon1.1-2026-12-07 | Second script. Loads the main script as a module (it checks its MD5 first), reuses its split, patches and saved models, and refuses to run unless it reproduces the test sets, the patch counts of Table 1 and the saved test predictions. Then it runs the checks and extra experiments. |
| `notebooks/CrossHazard_main_Colab.ipynb` | | The Colab notebook used for the main run. Cell 1 takes the xView2 download links, cell 2 is the main script. |
| `notebooks/CrossHazard_addon_Colab.ipynb` | | The Colab notebook used for the add-on. It writes both scripts to `/content` and runs the add-on. |
| `data_preparation/prepare_data.py` | June 2026 | Crops every labelled building from the xBD post-disaster images into a 224 × 224 patch and sorts the patches by hazard and damage class. This is the script that produced `processed_data.zip`. Its messages are in Turkish. |
| `split/b0_split_images.csv` | | The image-level split: every xBD image that contributes patches, with its hazard and whether it is in the training pool or the test pool (3,371 and 840 images). |
| `split/b0_test_manifest.csv` | | The 9,067 test patches with their label, image and event. |
| `split/inventory.csv` | | Patch counts per event and class (Table 1 of the paper; 193,651 patches). |

The notebooks contain short instructions in Turkish; the scripts and their comments are in English.

## Where each block appears in the paper

Main script:

| Block | Content | Paper |
| --- | --- | --- |
| INV | Data inventory and image-level split (20% of the images of each hazard form the test pool) | Section IV-B, Table 1 |
| B0 | Benchmark: six models (five architectures and an attention variant) on seven hazards, three seeds | Sections V-A to V-C, Tables 3 and 5 |
| ANA | Transfer matrices, HSM, CHTI, directional asymmetry, Kendall's W, dependence-aware tests | Sections IV-C, IV-G, V-B, V-D, Table 4, Figures 1 and 2 |
| B3 | Within-hazard controls: leave-one-event-out, image-grouped and random splits | Section V-E, Table 6 |
| B4 | Pooling six sources, DANN and Deep CORAL under one budget | Section V-F, Table 7 |
| B1 | Volume control with exactly matched per-class counts | Section V-F |
| B6 | Hazard-invariant model (HIDR) and the same network without its extra terms | Section V-F, Table 7 |
| B5 | DINOv2, frozen and LoRA, on the six-source pool (the block also trains DINOv2 on single sources) | Section V-F, Table 7 |
| B2 | Few-shot adaptation from the pooled model, 5, 10 and 20 labels per class, all seven targets | Section V-G, Table 8 |
| B7 | End-to-end evaluation on 240 full scenes with our own U-Net localizer | Sections IV-F and V-H, Table 9 |
| FIG | Grad-CAM mass inside the footprint, silhouette and kNN feature geometry | Section V-I, Figure 3 |

Add-on:

| Block | Content | Paper |
| --- | --- | --- |
| CHECK, RAW | Split and counts reproduced; byte-level (MD5) and perceptual-hash duplicate check of all 193,651 patches; uniqueness of xBD image identifiers | Sections IV-B and IV-H |
| D1 | Few-shot from ImageNet weights, short recipe and standard recipe | Section V-G, Table 8 |
| D2 | Volume control against every single source | Section V-F |
| D3 | Label-guided source choice with labels from the target's training images | Section V-G |
| D4 | Second, stronger localizer (all training scenes, 40,000 iterations) and the end-to-end evaluation again | Sections IV-F and V-H |
| D5 | Swin-B on the six-source pool, frozen and fully fine-tuned | Section V-F, Table 7 |
| D6 | Pool without the lowest-CHTI source | Off, not used |
| D7 | Pooled model trained on the few-shot labels with the standard recipe | Section V-G, Table 8 |

D5 also contains a Swin-B with SatlasPretrain (aerial imagery) weights. That arm ran but is not reported in the paper: its input scale and recipe were not tuned to building crops, and its scores fell below the guess from class shares, which points to the setup rather than to the backbone.

No model released for the xView2 challenge is used anywhere. Those models were trained on xBD itself and may have seen our test images.

## Data

xBD must be downloaded from xview2.org after registration. The experiments use the challenge training set and the Tier3 set (9,168 post-disaster scenes together).

1. Extract `train_images_labels_targets` and `tier3` into one folder, for example `data/xbd/`. Do not put the test or holdout sets in it; the script reads every post-disaster image it finds.
2. Run

   ```
   python data_preparation/prepare_data.py --xbd_dir data/xbd --output_dir data/processed --max_per_class 20000
   ```

   For every building polygon in the `features.xy` annotations the script takes the bounding box with 8 pixels of padding, resizes it to 224 × 224 and saves it as `data/processed/<hazard>/<class>/<event>_<image number>_<counter>.jpg`. Buildings labelled `un-classified` are skipped. At most 20,000 patches are kept per hazard and class; only the no-damage class reaches this cap.
3. Zip the result as `processed_data.zip` (containing `data/processed/...`) and put it in a Google Drive folder `global_damage/`. The main script unpacks it at the start of every Colab session.

The cap keeps the first 20,000 no-damage patches in the order the files are listed on disk, and that order can differ between machines. The other three classes are kept in full. The files in `split/` record exactly which images and test patches we used, and the add-on checks the patch counts against `inventory.csv` before it runs.

For the end-to-end block the main notebook downloads the raw xBD archives. Paste your own download links from xview2.org/download into cell 1 (they are personal and expire after a short time), or place the archives in `global_damage/xbd_raw/` on Drive. With neither, the script falls back to a Hugging Face mirror of xBD.

## Running

Main run:

1. Open `notebooks/CrossHazard_main_Colab.ipynb` in Colab and choose an A100 GPU with high RAM.
2. Paste the xView2 links into cell 1 and run all cells. Allow access to Google Drive.
3. The script first runs a small dry run of every block (PREFLIGHT, about 10 to 15 minutes) and then the full run (18.8 hours in our run). If the runtime stops, run all cells again: finished runs are kept on Drive and are not trained again.
4. Results go to `global_damage/results_revision/`, and everything is packed into `global_damage/revision_bundle.zip`.

Add-on:

1. Run it after the main run, with the same Drive folder.
2. Open `notebooks/CrossHazard_addon_Colab.ipynb` and run all cells.
3. The switches `RUN_ADDON` at the top of `crosshazard_addon.py` choose the blocks. In version 1.1 only D7 is on, because D1 to D5 had already run with version 1.0 on 7 December 2026. Version 1.1 differs from 1.0 only in these switches and the new block D7; the code of D1 to D6 is the same. To repeat every block, set all switches to `True` except `D6`.
4. Results go to `global_damage/results_revision/addon/`, and the bundle to `global_damage/addon_bundle.zip`.

The scripts can also run outside Colab: set `CH_DRIVE_DIR`, `CH_LOCAL` and `CH_DATA_ROOT` to local folders.

## Training settings

ImageNet weights, 224 × 224 input, Adam (learning rate 1e-4, weight decay 1e-4), cosine schedule, batch 32, 20 epochs, inverse-frequency weighted cross-entropy, last epoch kept, mixed precision (bf16). Seeds 42, 123 and 456. Table 2 of the paper lists all settings; Section IV-E describes the few-shot recipes.

## Software

Python 3 with PyTorch, torchvision, timm, scikit-learn, NumPy, pandas, Pillow and tqdm, as provided by Colab in December 2026. The scripts install `timm` if it is missing.

## License

The code is released under the MIT License (see `LICENSE`). xBD itself is distributed by xview2.org under its own license and is not included here; the split files list only xBD file names.
