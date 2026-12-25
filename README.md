# Site camera checks

This program watches a building-site camera stream and points out people who seem to have no helmet or high-visibility
vest, with a time and a face-blurred picture, so that a person can confirm or reject each case. **It is not
ready to find people without a helmet.** Trained on public pictures only, most of its "no helmet" calls on real site video were
wrong, because it took black hard hats for hair. After 100 labelled frames of the same site were added, the false calls on
new frames fell from 14 to 0 and it recognised more helmets and vests, but it still took cloth head coverings for helmets.
The test videos are edited films shot from outside the site with a zoom camera,
not fixed site cameras, and most people in them wear a helmet.

| Part | State |
|---|---|
| Reading the stream, reconnecting, tracking, rule, event page, CSV record | works, tested |
| Training on 800 public pictures | done: 100 epochs in 76 minutes, epoch 85 kept (`results/training.json`) |
| Second training with 100 labelled frames of the site | done: 40 epochs, last epoch used |
| 100 test frames from real site video | labels drafted by an AI assistant, checked by a second AI pass; the author checked the 30 "no helmet" cases |
| Accuracy on real site video | first version: **pass mark missed**. Second version: fewer false calls, still misses most cases |
| Alert counts on the full films | measured |
| Speed | **pending**, needs an idle computer |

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
100 frames. An AI assistant drafted the labels and a second AI pass checked them. The author looked at all 30 "no helmet" cases and found 0 wrong.

People without a helmet, per person:

| Method | People judged | Really without | Right | Wrong | Missed | Precision | Recall |
|---|---|---|---|---|---|---|---|
| The system | 270 | 30 | 12 | 29 | 18 | 29% | 40% |
| Colour rule (simple method) | 270 | 30 | 23 | 50 | 7 | 32% | 77% |
| Never alert (simple method) | 270 | 30 | 0 | 0 | 30 | n/a | 0% |

Boxes per class:

| Class | Labelled | Right | Wrong | Missed | Precision | Recall |
|---|---|---|---|---|---|---|
| Person | 383 | 248 | 38 | 135 | 87% | 65% |
| helmet | 240 | 166 | 52 | 74 | 76% | 69% |
| no_helmet | 30 | 15 | 53 | 15 | 22% | 50% |
| vest | 354 | 223 | 42 | 131 | 84% | 63% |
| no_vest | 7 | 4 | 26 | 3 | too few cases | too few cases |

* "No helmet", precision at least 50% and recall at least 50%: 29% (95% range 15% to 45%), **missed**, and 40% (27% to 55%), **missed**.
* "Helmet" boxes, precision at least 80% and recall at least 60%: 76%, **missed**, and 69%, pass.
* The colour rule, which has learned nothing, found 77% of the cases with a precision of 32%.
* What went wrong: 16 of the 29 false calls are black or dark hard hats taken for hair. 8 of the 18 missed cases are one person whose dark blue cloth head covering was taken for a helmet.
<!-- /auto -->

### Does it help to label some pictures of your own site first?

The 100 frames above were cut into windows and used to train on, together with the public pictures. The result was tested
on 100 frames from three other films of the same site ([`docs/design.md`](docs/design.md), "Second version of the detector").

<!-- auto:second_test -->
100 new frames, labelled in the same way. The author looked at all 11 "no helmet" cases and found 0 wrong.

| People without a helmet | People judged | Really without | Right | Wrong | Missed |
|---|---|---|---|---|---|
| First version, public pictures only | 204 | 11 | 1 | 14 | 10 |
| Second version, with 100 frames of this site | 204 | 11 | 1 | 0 | 10 |
| Colour rule (simple method) | 204 | 11 | 6 | 46 | 5 |

| Boxes | Labelled | First: precision | First: recall | Second: precision | Second: recall |
|---|---|---|---|---|---|
| Person | 254 | 89% | 64% | 83% | 80% |
| helmet | 193 | 85% | 80% | 81% | 92% |
| no_helmet | 11 | too few cases | too few cases | too few cases | too few cases |
| vest | 240 | 82% | 70% | 84% | 89% |
| no_vest | 3 | too few cases | too few cases | too few cases | too few cases |

* There are only 11 people without a helmet in these frames, fewer than the 20 asked for in advance. So the pass mark for "no helmet" gets no verdict, and the table gives counts only.
* **Half repaired.** False "no helmet" calls fell from 14 to 0: black hard hats are now recognised. But both versions found only 1 of the 11 cases. 9 of the 10 missed cases are a cloth head covering or bare head that the second version calls a helmet. The 11 cases are 5 people.
* By the rule set in advance, the second version does not count as better at finding people without a helmet: that needed more correct calls as well as fewer false ones.
* "Helmet" boxes of the second version, precision at least 80% and recall at least 60%: 81%, pass, and 92%, pass.
* On the 200 public pictures, AP50 went from 0.81 to 0.80 for helmet and from 0.63 to 0.63 for no_helmet.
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
| Film | Filmed | Length | Used for | Sampled frames with a person 120 px or taller |
|---|---|---|---|---|
| [09](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_09.webm) | 15 Apr 2025 | 11 min | first test, then training | 76% |
| [16](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_16.webm) | 12 May 2025 | 6 min | first test, then training | 76% |
| [20](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_20.webm) | 16 May 2025 | 20 min | first test, then training | 62% |
| [11](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_11.webm) | 24 Apr 2025 | 13 min | second test | 40% |
| [12](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_12.webm) | 6 May 2025 | 15 min | second test | 51% |
| [19](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_19.webm) | 14 May 2025 | 13 min | second test | 43% |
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
- "No helmet" does not mean "breaks a rule". Most of the people without a helmet in these films wear a cloth head covering.
  In Great Britain, turban-wearing Sikhs are [exempt from the duty to wear head protection at work](https://www.hse.gov.uk/contact/faqs/sikhs-head-protection.htm).
  The program cannot tell who is exempt and must not guess. This is one more reason why a person decides on every alert.
- The "no helmet" cases come from a handful of people who appear in many frames, so they say little about people in general.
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
