# Prepare Spanish and French data

Run the commands from the SDGP repository root. Use `lang=es` for Spanish or
`lang=fr` for French. If you already have 96 × 96 lip clips, start at step 3.


| Language | Training domains | Validation | Target test |
| --- | --- | --- | --- |
| Spanish (`es`) | MuAViC + AVSpeech | MuAViC | ViSpeR-Wild |
| French (`fr`) | MuAViC + AVSpeech | MuAViC | ViSpeR-Wild |


## 1. Download and segment the videos

- **[MuAViC](https://github.com/facebookresearch/muavic)** · Follow the [data preparation instructions](https://github.com/facebookresearch/muavic#getting-data) for Spanish or French. Use the training and validation clips with their original-language transcripts.
- **[AVSpeech](https://looking-to-listen.github.io/avspeech/download.html)** · Download the original AVSpeech training videos and use the official segment boundaries. Download the [VSR-Low](https://github.com/JeongHun0716/vsr-low) automatic labels for Spanish and French.
- **[ViSpeR-Wild](https://github.com/YasserdahouML/visper#downloading-the-data)** · Download the French or Spanish `test_wild` videos and transcripts using the official video list and metadata. We use the provided face bounding boxes to track the speaker.

Prepare each clip at **25 fps**. Each MP4 video and its UTF-8 TXT transcript must
have the same filename except for the extension. Save only the utterance in the
TXT file. Place each pair directly in its split directory.

```text
origin/
  muavic/es/train/
    001.mp4
    001.txt
    002.mp4
    002.txt
    003.mp4
    003.txt
    ...
  muavic/es/valid/
  AVSpeech/es/train/
  ViSpeR-Wild/es/test/
```

## 2. Extract lip clips

Install the project requirements, a matching PyTorch/torchvision pair and
[Git LFS](https://git-lfs.com/) for the detector weights. Install the
[RetinaFace](https://github.com/hhj1897/face_detection) and
[FAN](https://github.com/hhj1897/face_alignment) predictors.

```bash
git lfs install
pip install git+https://github.com/hhj1897/face_detection.git git+https://github.com/hhj1897/face_alignment.git
lang=es
python dataset_preparation/process_lip.py --lang "$lang" --root origin --output processed_lip
```

Without speaker annotations, the script selects the largest detected face. It interpolates missing
landmarks, aligns the face, and saves a **96 × 96 color MP4 at 25 fps** with
the original TXT. Output follows the input tree, with `valid` renamed to `val`.
Completed pairs and stems listed in each split's `failed.txt` are skipped on
reruns. Remove a stem from that file to retry it. The standard predictors run
frame by frame. Compatible batched predictors use `--batch-size` (default 16).

## 3. Build LMDBs

Install the native TurboJPEG library (e.g. `sudo apt install libturbojpeg0`
on Ubuntu). Use a fresh output directory for each conversion.

```bash
lang=es
python dataset_preparation/prepare_dataset.py --lang "$lang" --root processed_lip --output data
```

| Input under `processed_lip/` | Output under `data/` |
| --- | --- |
| `muavic/es/train` + `AVSpeech/es/train` | `muavic-avspeech/es/train` |
| `muavic/es/val` | `muavic/es/val` |
| `ViSpeR-Wild/es/test` | `ViSpeR-Wild/es/test` |

Each LMDB uses decimal sample indices starting at zero. Records contain JPEG
frames (`video`), frame count (`length`), space-separated SentencePiece IDs
(`word_chinese_token`) and `genre_id` (MuAViC 0, AVSpeech 1, ViSpeR-Wild 2).
Each directory includes `length.pkl` and `genre_id.pkl`. Return to the
[training guide](../README.md#prepare-the-data) to generate priors.
