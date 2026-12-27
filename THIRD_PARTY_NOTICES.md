# Third-party notices

This file lists the origin and licences of adopted code, libraries, pretrained weights
and datasets. The licence texts of the code were read in the linked repositories in
December 2026. No licence has been chosen for this repository itself.

## Code adopted in this repository

### RD++

`models/rd_plus_plus/src/train.py` is derived from the official implementation:
Bottleneck, decoder, projection layers, losses and the anomaly map follow its structure.

- Tran Dinh Tien et al.: *Revisiting Reverse Distillation for Anomaly Detection*,
  CVPR 2023. <https://github.com/tientrandinh/Revisiting-Reverse-Distillation>, MIT
- which builds on Hanqiu Deng, Xingyu Li: *Anomaly Detection via Reverse Distillation
  from One-Class Embedding*, CVPR 2022. <https://github.com/hq-deng/RD4AD>, MIT

```
MIT License

Copyright (c) 2023 Tran Dinh Tien
Copyright (c) 2022 hq-deng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The residual blocks of the encoder, bottleneck and decoder follow the ResNet of
[torchvision](https://github.com/pytorch/vision):

```
BSD 3-Clause License

Copyright (c) Soumith Chintala 2016, 
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### SimpleNet

`models/simplenet/src/` is derived from the official implementation: the same steps and
configuration in rewritten form. `third_party/simplenet_official/` contains unmodified files
of commit `351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b`, which are used for comparison only.

- Zhikang Liu et al.: *SimpleNet: A Simple Network for Image Anomaly Detection and
  Localization*, CVPR 2023. <https://github.com/DonaldRR/SimpleNet>, MIT,
  Copyright (c) 2023 DonaldRR, text in
  [`third_party/simplenet_official/LICENSE`](third_party/simplenet_official/LICENSE)
- According to its file headers, this code is based on PatchCore,
  <https://github.com/amazon-science/patchcore-inspection>, Apache-2.0
- `third_party/simplenet_official/resnet.py` follows the ResNet of torchvision, BSD 3-Clause
  (text above)

## Reimplemented methods

These files implement a published method on their own. A comparison with the official
repository (December 2026) found no common code lines; the repository is listed as the
origin of the method.

| Files | Publication | Official code | Licence |
|---|---|---|---|
| `models/anomalydino/src/` | Damm et al.: *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*, WACV 2025 | <https://github.com/dammsi/AnomalyDINO> | Apache-2.0 |

## Libraries that provide a method or a part of it

They are installed in the containers and not included in this repository.

| Library | Used for | Licence |
|---|---|---|
| [anomalib](https://github.com/open-edge-platform/anomalib) 1.2.0 | PatchCore (Roth et al.: *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022) | Apache-2.0 |
| [timm](https://github.com/huggingface/pytorch-image-models) 1.0.25 | backbone of PatchCore | Apache-2.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2) | backbone of AnomalyDINO, loaded from torch.hub | Apache-2.0 |
| [torchvision](https://github.com/pytorch/vision) 0.16.0 | backbones of RD++ and SimpleNet, preprocessing | BSD 3-Clause |
| [GeomLoss](https://github.com/jeanfeydy/geomloss) 0.2.6 | optimal transport loss of RD++ | MIT |

Further dependencies are listed in `models/*/requirements.txt` and `requirements.txt`.

## Pretrained weights

| Weights | Used by | Source | SHA-256 |
|---|---|---|---|
| `resnet50.a1_in1k` | PatchCore | timm, Hugging Face Hub, `model.safetensors` | `773525d5821d…` |
| `wide_resnet50_2`, `IMAGENET1K_V1` | RD++, SimpleNet | torchvision, `wide_resnet50_2-95faca4d.pth` | `95faca4d1122…` |
| `dinov2_vits14` | AnomalyDINO | DINOv2, `dinov2_vits14_pretrain.pth` | `b938bf1bc15c…` |

`tools/model_weights.py` downloads them once and checks the complete digests, which are listed in
`benchmark/weights.py`. According to the sources (December 2026), none of the three files has
changed since 2023, so they are the files that the reference runs of April 2026 downloaded. The
first runs did not store a digest; the comparison with their results is the only direct test.

Their licences were not checked separately. The
saved detectors (`detector.pt`) contain these weights; check the terms before passing
detectors on.

## Datasets

The datasets are not included. Their terms apply to every use, also to example images
in publications.

| Dataset | Source | Licence |
|---|---|---|
| MVTec AD (Bottle, Wood) | <https://www.mvtec.com/company/research/datasets/mvtec-ad> | CC BY-NC-SA 4.0, no commercial use |
| MVTec AD 2 (Can, Vial) | <https://www.mvtec.com/company/research/datasets/mvtec-ad-2> | CC BY-NC-SA 4.0, no commercial use |
| VisA (PCB1) | <https://github.com/amazon-science/spot-diff> | CC BY 4.0 |
| Casting Product Image Data | Kaggle | **not verified**, check the Kaggle page of the dataset |
