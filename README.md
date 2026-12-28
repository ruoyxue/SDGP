# SDGP

The official code of *Rethinking Domain Generalization in Lip Reading: A Dependency Reliability Perspective*.

## Setup

Use Python 3.10 and install PyTorch for your hardware. Run commands from the repository root.

```bash
pip install -r requirements.txt
```

Download the official [AV-HuBERT Base checkpoint](https://dl.fbaipublicfiles.com/avhubert/model/lrs3_vox/clean-pretrain/base_vox_iter5.pt) (LRS3 + VoxCeleb2, English, clean pretraining, no fine-tuning).
Save it as `checkpoints/base_vox_iter5.pt`.

## Checkpoints

| MODEL | WER (%) | URL |
| --- | --- | --- |
| AV-HuBERT Base + SDGP (Spanish) | 54.3 (ViSpeR-Wild) | [BaiduNetdisk](https://pan.baidu.com/s/1Vp_oUq_dOei5hfNl0qPrGw?pwd=uin4) (key: `uin4`) |
| AV-HuBERT Base + SDGP (French) | 53.1 (ViSpeR-Wild) | [BaiduNetdisk](https://pan.baidu.com/s/1nxNHEcaimCBXDAmSIHtawA?pwd=pmdt) (key: `pmdt`) |

## Prepare the data

Follow the [dataset preparation guide](dataset_preparation/README.md) to download
MuAViC, AVSpeech and ViSpeR-Wild, extract 96 × 96 lip clips and build the LMDBs.

Generate the dependency tables from training clips of at most 500 frames.

```bash
lang=es  # or fr
python -m priors.generate --lang $lang --train data/muavic-avspeech/$lang/train --output data/muavic-avspeech/$lang
```

## Training and inference

Train the Spanish (es) or the French (fr) model using the following code:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py --lang es
```

Inference after training:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --lang es --mode test --checkpoint runs/es/last.ckpt
```

## LipWild-G7 Access

LipWild-G7 is a Chinese lip-reading dataset covering seven genres. Access is limited to non-commercial academic research at universities and research institutes.

Please complete the [Dataset Release Agreement](LipWild-G7-Agreement.pdf) and email the signed PDF from your institutional email address to `ruoyao.xue@whu.edu.cn` with the subject **LipWild-G7 access request**. Approved applicants will receive a private download link by email.

Speakers and rights holders with privacy concerns may contact ruoyao.xue@whu.edu.cn to request the removal of their respective data.

## Acknowledgments

We thank the authors of [AV-HuBERT](https://github.com/facebookresearch/av_hubert) and [ESPnet](https://github.com/espnet/espnet) for sharing their code. Our visual encoder builds on AV-HuBERT, and our decoder and CTC prefix search are adapted from ESPnet. The original code retains its respective copyright notices and licenses.
