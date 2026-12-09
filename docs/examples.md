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
