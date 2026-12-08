# Third-party sources

This repository contains course-project wrappers, numerical checks, recorded
measurements, and illustrative outputs. Official pretrained implementations,
checkpoints, and datasets are downloaded from their providers rather than
redistributed here. Exact revisions and SHA256 values are in resources.lock.json.

- UniDepth / UniDepthV2: https://github.com/lpiccinelli-eth/UniDepth (CC BY-NC 4.0).
- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2.
- Video Depth Anything: https://github.com/DepthAnything/Video-Depth-Anything.
- NYU Depth V2: https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html.
- Middlebury: https://vision.middlebury.edu/stereo/submit3/.
- CVPR author kit, downloaded for later report preparation: https://github.com/cvpr-org/author-kit.

The two Depth Anything Small checkpoints used here are Apache 2.0; other sizes
may have different terms. Preserve the upstream notices in downloaded code and
observe each provider's model and dataset terms. The rollercoaster clip is the
official Video Depth Anything example. The videos and NYU figures here are limited
illustrative outputs derived from those sources. Bibliographic entries are in
docs/references.bib. No independent license is granted over upstream assets.

## Part3: UniDepthV2 boundary-aware refinement

- UniDepthV2 remains the metric-depth backbone. Its source and foundation weights
  are obtained separately under the upstream CC BY-NC4.0 terms; no pretrained
  backbone tensors are redistributed in `part3/weights`.
- Segment Anything: https://github.com/facebookresearch/segment-anything,
  commit `dca509fe793f601edb92606367a655c15ac00fdf`, Apache2.0. The official
  ViT-B checkpoint is downloaded separately. We use automatic class-agnostic
  object/part masks, with scikit-image SLIC for remaining background regions.
- scikit-image SLIC: https://scikit-image.org/docs/stable/api/skimage.segmentation.html.
  Observe the scikit-image BSD license. OpenCV/SciPy/PyTorch retain their own licenses.
- Flow Matching for Generative Modeling (Lipman et al.),
  https://arxiv.org/abs/2210.02747, supplies the velocity-matching formulation.
- Predicting Sharp and Accurate Occlusion Boundaries in Monocular Depth Estimation
  Using Displacement Fields (Ramamonjisoa, Du and Lepetit, CVPR2020),
  https://arxiv.org/abs/2002.12730, is prior work for displacement-based refinement.
  We do not claim to invent depth warping. Our course exploration uses a bounded
  scalar normal lattice, SAM support, interior protection and matched FM controls.
- The small checkpoints under `part3/weights` are this project's learned
  postprocessors, including a frozen recurrent base and boundary heads. Their
  training uses NYU and UniDepth predictions; upstream model/data restrictions
  still apply. They are not SAM, UniDepth or DepthFM foundation checkpoints.
- No GRPO, pretrained DepthFM parameters or third-party temporal-flow code is
  part of the selected Part3 method. NYU illustrations are limited educational
  examples and are attributed to the dataset.


## Official Part3 efficient model update

`four_13_gpu` replaces online SAM inference with a 118,739-parameter task-feature
student trained from frozen SAM targets. SAM remains a training teacher and a
historical baseline; it is not loaded by official inference. GPU geometry and
new heads are project code/weights. The original UniDepth and dataset restrictions
continue to apply. New checkpoint hashes are in `part3/weights/efficient/manifest.json`.
No foundation checkpoints or system driver libraries are redistributed.
