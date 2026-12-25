# Site camera checks

This program watches a building-site camera stream and points out people who seem to have no helmet or high-visibility
vest, with a time and a face-blurred picture, so that a person can confirm or reject each case. **So far the stream
handling, tracking, event record, labelling page and scoring programs work and are tested; the detector has not been
trained yet, so no accuracy is claimed.** The test videos are edited films shot from outside the site with a zoom camera,
not fixed site cameras, and most people in them wear a helmet.

| Part | State |
|---|---|
| Reading the stream, reconnecting, tracking, rule, event page, CSV record | works, tested |
| Training on 800 public pictures | done: 100 epochs in 76 minutes, epoch 85 kept (`results/training.json`) |
| 100 test frames from real site video | labels drafted by an AI assistant, checked by a second AI pass; the author checked the 30 "no helmet" cases |
| Accuracy, alert counts, speed | programs ready and tested on made-up inputs, **numbers pending** |

## How it works

```mermaid
flowchart LR
  A[Camera, RTSP stream] --> B[Reader: 5 frames per second, reconnects]
  B --> C[YOLO11n finds people, helmets, bare heads, vests]
  C --> D[ByteTrack gives each person a number]
  D --> E{Missing for 3 s in a row?}
  E -->|once per person| F[Event with blurred picture]
  F --> G[Page: confirmed or false alarm]
  G --> H[CSV inspection record]
```

- **RTSP** (Real Time Streaming Protocol) is what most site cameras speak. **YOLO11n** is a small object-detection
  network. **ByteTrack** follows each person from frame to frame.
- Seeing the helmet once ends the run. If nothing is found near the head, the state is "unknown", never "missing".
- Pictures are blurred before they are written to disk. The blur depends on the detector: a person it misses stays sharp.
- The questions, pass marks and the way the test frames were drawn were fixed first: [docs/design.md](docs/design.md).

## Results

Every number below is written by a program from the files in `results/`. A test fails if they differ.

### Three forced stream drops

<!-- auto:drops -->
| What was broken | Switched off for | Recovered | Seconds until a new picture | Attempts | Within 15 s |
|---|---|---|---|---|---|
| camera stops sending | 5.0 s | yes | 3.6 | 5 | pass |
| camera and server go away | 5.5 s | yes | 1.6 | 2 | pass |
| picture freezes | 8.0 s | yes | 1.0 | 1 | pass |
<!-- /auto -->

"Seconds until a new picture" counts from the moment the stream was switched on again. No detector is involved.
One run on one computer, with sender, server and reader on the same machine.

### Accuracy on the 200 validation pictures

<!-- auto:validation -->
| Class | Labelled | AP50 | Precision | Recall | Pass mark for AP50 |
|---|---|---|---|---|---|
| helmet | 294 | 0.81 | 93% | 76% | 0.60: pass |
| gloves | 381 | 0.81 | 94% | 74% |  |
| vest | 340 | 0.91 | 95% | 89% | 0.60: pass |
| boots | 481 | 0.74 | 89% | 65% |  |
| goggles | 139 | 0.94 | 96% | 94% |  |
| Person | 481 | 0.93 | 96% | 88% | 0.60: pass |
| no_helmet | 179 | 0.63 | 88% | 58% | 0.40: pass |
| no_goggle | 82 | 0.41 | 55% | 45% |  |
| no_gloves | 203 | 0.64 | 90% | 58% |  |
| no_boots | 178 | 0.66 | 93% | 63% |  |
| forklift | 73 | 0.81 | 90% | 78% |  |
| no_vest | 130 | 0.66 | 92% | 67% | 0.40: pass |
<!-- /auto -->

These figures are a little kind to the model. The epoch that was kept and the score limits behind precision and recall were
chosen on the same 200 pictures. The labelled video frames below are the test that counts.

### Accuracy on 100 labelled frames of real site video

<!-- auto:site_frames -->
**Pending.** The frames are labelled but not scored yet. There is no precision or recall on real site video.
<!-- /auto -->

### Alerts on the full films: frame by frame, with a timer, with tracking

<!-- auto:alerts -->
| Item | Every frame | Timer, no tracking | Tracking and 3 s in a row | At most 10% of the first? |
|---|---|---|---|---|
| no helmet | 4710 | 154 | 58 | pass |
| no vest | 1303 | 101 | 10 | pass |
<!-- /auto -->

### Speed at 1280 x 736

<!-- auto:speed -->
**Pending.** Will be measured with the trained model.
<!-- /auto -->

### Training time

<!-- auto:training -->
Batch size 8, 100 epochs, at most 2.2 GB of the 4 GB card.
<!-- /auto -->

### Do the tests notice mistakes?

<!-- auto:tests -->
39 of 39 deliberate mistakes planted in the code were caught by the tests (`results/mutation_check.json`).
<!-- /auto -->

## Data

- **Training pictures:** [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) by the
  Ultralytics team, CC BY 4.0. 1,000 pictures (800 for training, 200 for validation), 12 classes. The authors say it
  combines human-collected and generated pictures. It does not say which are which, so validation numbers partly
  describe artificial pictures. One validation picture shows the same scene as a training picture with another person in it
  (`results/split_check.json`); it is kept, because the split is the authors'.
- **Test videos:** three films of a building site in London by Acabashi on Wikimedia Commons, CC BY-SA 4.0:

<!-- auto:videos -->
| Film | Filmed | Length | Sampled frames with a person 120 px or taller |
|---|---|---|---|
| [09](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_09.webm) | 15 Apr 2025 | 11 min | 76% |
| [16](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_16.webm) | 12 May 2025 | 6 min | 76% |
| [20](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_20.webm) | 16 May 2025 | 20 min | 62% |
<!-- /auto -->

The other five films that were measured are in `results/video_choice.csv`. None of the films is used for training or for
choosing any setting. Pictures and films are not in this repository; `tools/fetch_data.py` downloads them and checks
their SHA-256. Full credits: [ATTRIBUTION.md](ATTRIBUTION.md).

## Run it

Python 3.11, [ffmpeg](https://ffmpeg.org) and, for the stream, [MediaMTX](https://github.com/bluenviron/mediamtx)
(Windows: `winget install bluenviron.mediamtx`).

```bash
python -m venv .venv && source .venv/Scripts/activate      # Linux: .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest                       # tests, no downloads needed

python -m tools.fetch_data             # about 2.5 GB
python -m tools.pick_frames --extract  # the 115 pictures for labelling
python -m tools.label                  # labelling page
python -m tools.train                  # continues by itself after an interruption
python -m tools.run_all                # export, all results, README numbers
```

Watch a stream (two terminals), then open http://127.0.0.1:8080:

```bash
python -m tools.camera --film 16
python -m sitecam.run --source rtsp://127.0.0.1:8554/site
python -m sitecam.run                  # or: only the events already recorded, no camera
```

## Limits

- Not a safety system. It can miss people, and it only looks for two things.
- Three films, one site, daylight, one country. A fixed wide-angle camera would show people much smaller.
- The films cut and fade between scenes. Each cut ends every track, which a real fixed camera would not do.
- People under 80 px in a 1080p picture are not judged. Gloves, boots and goggles are not judged on video.
- The 100 frames were mostly drawn from seconds in which a stock person detector saw somebody. That makes recall look
  better than it is; 20 frames were drawn without it to show how much.
- A real site would also need rules on who may see the pictures and how long they are kept.

## Licence

Code: [AGPL-3.0](LICENSE), because it uses the Ultralytics library, which has that licence. Author: Wenjie Luo
([LUOaini1213](https://github.com/LUOaini1213)), 2026. Films, pictures and borrowed code keep their own licences.

## 中文摘要

1. 这个程序看工地摄像头的视频流，发现有人几秒钟都没戴安全帽或没穿反光衣，就记一条，附时间和打了码的截图，由人来确认。
2. 断线重连、跟踪、报警规则、网页、导出记录、标注页和评分程序都已做好并测过；识别模型还没训练，所以现在没有任何准确率数字。
3. 100 张测试图已按事先写好的规则选好，等人亲手标注；标注页不显示模型结果。
4. 测试视频是别人在工地外用变焦镜头拍的剪辑片，不是固定摄像头，里面大多数人戴着安全帽，“没戴帽”的样本可能很少，少于 20 个就只报个数。
5. 训练图来自 Construction-PPE（CC BY 4.0，部分是生成的图），视频来自 Wikimedia Commons 的 Acabashi（CC BY-SA 4.0）。
