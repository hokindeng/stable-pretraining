# All image methods on ImageNet-100

One table for the 73 methods of the library that train on images alone: same
backbone, same schedule, same evaluation. No results are published here yet.

| Setting | Value |
|---|---|
| Data | `clane9/imagenet-100`, 126,689 training and 5,000 validation images |
| Backbone | ViT-S/16 at 224 px, from scratch (exceptions are in the Note column) |
| Schedule | 400 epochs, batch 256, 10 warmup epochs, cosine decay, one seed |
| Optimizer | AdamW; learning rate and weight decay per method in `recipes.py` |
| Heads and losses | defaults of the method class, or `benchmarks/imagenet10` |
| Evaluation | frozen features of a center crop; linear classifier and 20-NN |

**Evaluation.** The same code scores every method (`evaluate.py`). It keeps two
features, the vector the method returns and the mean of the final patch tokens. The
better one, and the weight decay of the classifier, are chosen on 10% of the training
images; validation accuracy is only reported.

**Not covered.** COSTAR, FLIP, LeHami, LeVLJEPA, LeWM, PointJEPA, RCaux, SigLIP,
SubJEPA and TS2Vec need text, video, series, trajectories or points.

**Read with care.** SALT and MIMRefiner start from the MAE run, so they see 800 epochs.
BEiT uses a random-projection tokenizer. LFR trains its encoder in one epoch out of six.
LocalDIM needs a convnet and uses ResNet-18. CMC trains two encoders. Methods with local
crops process more pixels per epoch. PIRL and CMC were designed for ResNets and collapse
here with their linear heads on a ViT; `head_norm=True` puts a batch norm in front of the
heads. CMC uses in-batch negatives only.

**Changed for speed** (`fast.py`). A Trainium chip compiles one program per tensor
shape, so a few shapes are limited. The predictor and target masks of IJEPA, IWM and
the other multi-block methods, SALT included, keep a multiple of 8 patches. Attention
over a very large batch runs in two or more parts, with the same result. While a queue fills up,
the loss uses its latest 2^k entries; once it is full, all of them. Hue and blur run in
OpenCV. The same code runs on every accelerator.

## Run

```bash
bash setup_neuron.sh /data                 # environment, download, decode (Trainium)
source /data/env.sh
python pilot.py --data /data/in100 --out /data/pilot          # speed of every recipe
python launch.py --data /data/in100 --out /data/runs --slots 16 --machine 0/2 \
    --measured /data/pilot/measured.json --sync s3://BUCKET/PREFIX
python collect.py /data/runs --out table.md --json results.json
```

Programs compiled in the pilot are in `/tmp/neff_cache`. Archive that folder, and
`NEFF_CACHE=s3://BUCKET/neff_cache.tgz bash setup_neuron.sh /data` starts the next
machine with them.

Any command can be repeated: finished runs are skipped and stopped ones resume from
their last checkpoint. `python data.py --parquet DIR --out DIR` prepares the images on
other machines, and `train.py METHOD --accelerator gpu --devices 1` runs one method.

`check.py` runs every recipe for a few steps, with a stop and a resume; `test_sweep.py`
tests the evaluation and the scheduler.
