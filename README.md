# HHSGNN: Run Instructions

## 1. Run Dataset 1

```bash
python main_branch_junction_snn_dualpath_mixer.py --preset dataset1
```

This is equivalent to:

```bash
--data-path "C. elegans_somatic nervous system" \
--branch-seq-len 128 \
--hidden-dim 96 \
--dropout 0.3 \
--label-smoothing 0.02 \
--augment-prob 0.25 \
--augment-scale 0.004
```

## 2. Run Dataset 2

```bash
python main_branch_junction_snn_dualpath_mixer.py --preset dataset2
```

This is equivalent to:

```bash
--data-path zebrafish_main \
--branch-seq-len 64 \
--hidden-dim 64 \
--dropout 0.25 \
--label-smoothing 0.05 \
--augment-prob 0.5 \
--augment-scale 0.008
```

## 3. Override Parameters Manually

```bash
python main_branch_junction_snn_dualpath_mixer.py \
  --preset dataset2 \
  --epochs 100 \
  --hidden-dim 96 \
  --lr 5e-5 \
  --log-dir log_exp01 \
  --model-dir models_exp01
```

## 4. Show All Arguments

```bash
python main_branch_junction_snn_dualpath_mixer.py --help
```
