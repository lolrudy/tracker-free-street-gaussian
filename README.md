# Street Gaussians without 3D Object Tracker

Official implementation of *Street Gaussians without 3D Object Tracker*
(ICCV 2025).

### [Paper](https://arxiv.org/abs/2412.05548) | [Project Page](https://lolrudy.github.io/No3DTrackSG/)

> Street Gaussians without 3D Object Tracker

> Ruida Zhang, Chengxi Li, Chenyangguang Zhang, Xingyu Liu, Haili Yuan, Yanyan Li, Xiangyang Ji, Gim Hee Lee

## Getting Started

### Environment Setup
Our code is developed on Ubuntu 20.04 using Python 3.9 and pytorch=2.2.1+cu118. We recommend using conda for the installation of dependencies.

```bash
conda env create -f environment.yml
conda activate street-gaussians
pip install -e submodules/depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

The first DINOv2 feature-extraction run downloads the selected model through
`torch.hub`; later runs use PyTorch's local cache.

### Preparing Dataset
Follow detailed instructions in [Prepare Dataset](docs/prepare_data.md). 

We only use dynamic32 and static32 split.

``` bash
python preprocess_main.py --split validation --data_root DATA-ROOT --target_dir data/waymo/processed/streetgaussian --workers 1 --split_file data/waymo_splits/val_dynamic.txt
```

### Training

For training first clip (eg. 0-49 frames), run 

```bash
python train.py \
    -s $data_dir \
    --model_path $save_dir \
    --force_reload \
    --lambda_vehicle_dx 10 \
    --start_time 0 \
    --end_time 49 \
    --stride 10
```
Here, ``model_path`` specifies where training outputs (e.g., models and logs) are saved. ``start_time`` and ``end_time`` define the selected video clip, and ``stride`` sets the frame sampling interval (every N frames), which are used for testing.

For training next clip (eg. 50-99 frames), change ``start_time`` and ``end_time`` to 50, 99 respectively.

Also, you can load an existing checkpoint with ``start_checkpoint``:
```bash
python train.py \
    -s $data_dir \
    --model_path $save_dir \
    --start_checkpoint "$ckpt_dir/chkpnt_fine_30000.pth" \
    --force_reload \
    --lambda_vehicle_dx 10 \
    --start_time 0 \
    --end_time 49 \
    --stride 10
```
### Evaluation and Visualization

You can visualize and evaluate a checkpoint by adding `--eval_only`:

```bash
python train.py \
    -s $data_dir \
    --model_path $save_dir \
    --start_checkpoint "$ckpt_dir/chkpnt_fine_30000.pth" \
    --force_reload \
    --lambda_vehicle_dx 10 \
    --start_time 0 \
    --end_time 49 \
    --stride 10 \
    --eval_only
```

Then you can get rendering RGB videos, ground truth RGB videos, depth videos, dynamic rgb videos and static rgb videos.

## License

This repository is released under the research-only, non-commercial terms in
[LICENSE.md](LICENSE.md). The bundled third-party components retain their own
licenses; see the license files under `submodules/`.

## Citation

If you find this project helpful, please consider citing the following paper:
```
@inproceedings{zhang2025street,
    title={Street gaussians without 3d object tracker},
    author={Zhang, Ruida and Li, Chengxi and Zhang, Chenyangguang and Liu, Xingyu and Yuan, Haili and Li, Yanyan and Ji, Xiangyang and Lee, Gim Hee},
    booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
    pages={25722--25734},
    year={2025}
}
```
