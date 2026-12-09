# Examples: reproducing the paper on the evaluation data

These steps download the datasets used in the paper and run POTR on Truck. Commands use
`cargo run --release --`; with a pre-built binary use `potr` instead.

1. Fetch the paper text and the evaluation data (large downloads, sizes are in the script):

   ```bash
   scripts/fetch_data.sh paper    # paper PDF and text
   scripts/fetch_data.sh tandt    # Tanks & Temples + Deep Blending images (~0.7 GB)
   scripts/fetch_data.sh models   # INRIA pretrained models (~14.7 GB)
   scripts/fetch_data.sh 360      # Mip-NeRF 360 scenes (~15 GB)
   ```

   Data goes to `data/` and `docs/reference/`, both gitignored. Layout the code expects:
   `data/models/<scene>`, `data/tandt/{truck,train}`, `data/db/{drjohnson,playroom}`,
   `data/360/<scene>`.

2. Check the GPU:

   ```bash
   cargo run --release -- info
   ```

3. Evaluate a pretrained model. This is also the render parity check:

   ```bash
   cargo run --release -- eval --model data/models/truck --dataset data/tandt/truck
   ```

   Truck must give **PSNR 24.989 / SSIM 0.8750**.

4. Compress it:

   ```bash
   cargo run --release -- encode --model data/models/truck --dataset data/tandt/truck \
       --out out/truck.potr --q 0.5 --eval
   ```

5. Decode it back to an INRIA-layout PLY:

   ```bash
   cargo run --release -- decode out/truck.potr --out out/truck_decoded.ply
   ```

6. For POTR-FT, use `finetune-encode`. It encodes, then runs 2 cycles of decode, fine-tune
   and re-encode:

   ```bash
   cargo run --release -- finetune-encode --model data/models/truck \
       --dataset data/tandt/truck --out out/truck_ft.potr --q 0.5
   ```

## Models exported in another frame (Spirula Studio, y-up exports)

Some trainers export the model with other axes than the COLMAP cameras it was trained
on; Spirula Studio's `--export-y-up` gives model = (−x, −z, −y) of the COLMAP frame.
potr compares the splat centres with COLMAP's points3D and warns:

```
WARN potr_io::frame] !!! the model and the cameras appear to be in different frames: ...
Pass --frame -x,-z,-y (or --frame auto).
```

Without the fix the cameras see only part of the model, and `prune` / `encode` would
delete what they cannot see. Pass the suggested frame (or let potr fit it) to every
command:

```bash
potr eval   --model scene.ply --dataset <dataset>/undistorted --resolution 4 --frame auto
potr encode --model scene.ply --dataset <dataset>/undistorted --resolution 4 \
    --frame -x,-z,-y --out scene.potr --q 0.5 --eval
```

The frame given to `prune`, `compact` or `encode` is stored in the output's
`.cfg_args` sidecar (`potr_frame`), so `potr eval --model scene.potr --dataset ...`
uses it without repeating `--frame`; an explicit `--frame` overrides it.

`--frame` only rotates the cameras (D-FRAME); a model with a different scale or offset
cannot be corrected this way.
