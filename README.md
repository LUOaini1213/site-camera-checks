# Site camera checks

This program watches a building-site camera stream and points out people who seem to have no helmet or high-visibility
vest, with a time and a face-blurred picture, so that a person can confirm or reject each case. **It is not
ready to find people without a helmet.**

<!-- auto:intro -->
Trained on public pictures only, the first version found 12 of 30 such cases on real site video and raised 29 false ones, mostly because it took black hard hats for hair. After 100 labelled frames of the same site were added to the training, the second version raised 0 false calls on 100 new frames instead of 14, but it hardly ever says "no helmet" any more: it found 1 of 11 cases, a passer-by on the road, and 0 of the 10 on the site.
<!-- /auto -->

The test videos are edited films shot from outside the site with a zoom camera, not fixed site cameras, and most people in
them wear a helmet.

<!-- auto:state -->
| Part | State |
|---|---|
| Reading the stream, reconnecting, tracking, rule, event page, CSV record | works, tested |
| First version, trained on 800 public pictures | done: 100 epochs in 76 minutes, epoch 85 kept (`results/training.json`) |
| Second version, with 100 labelled frames of the site | done: 40 more epochs, last epoch used |
| 200 test frames from real site video | labels drafted by an AI assistant and checked by a second AI pass; the author looked only at the "no helmet" heads (30 and 11) |
| Accuracy on real site video | first version: **pass mark missed**. Second version: too few cases for a verdict; close to never alerting |
| Third version, a second look at every head | built and tested, see below |
| Alert counts on the full films | measured with the first version |
| Speed of the detector | **pending**, needs an idle computer |
<!-- /auto -->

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
- The third version adds an option between detector and rule: every head is cut out and judged again by a second small program.
- Pictures are blurred before they are written to disk. The blur depends on the detector: a person it misses stays sharp.
- The questions, pass marks and the way the test frames were drawn were fixed first: [docs/design.md](docs/design.md).

## Results

Every result in this file is written by a program from the files in `results/` and `data/`. A test fails if they differ.
What caused an error and how many different people there are was judged by eye by an AI assistant (`data/error_review.json`).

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
| Never alert (simple method) | 204 | 11 | 0 | 0 | 11 |
| Colour rule (simple method, on the second version's person boxes) | 204 | 11 | 6 | 46 | 5 |

| Boxes | Labelled | First: precision | First: recall | Second: precision | Second: recall |
|---|---|---|---|---|---|
| Person | 254 | 89% | 64% | 83% | 80% |
| helmet | 193 | 85% | 80% | 81% | 92% |
| no_helmet | 11 | too few cases | too few cases | too few cases | too few cases |
| vest | 240 | 82% | 70% | 84% | 89% |
| no_vest | 3 | too few cases | too few cases | too few cases | too few cases |

* There are only 11 people without a helmet in these frames, fewer than the 20 asked for in advance. So the pass mark for "no helmet" gets no verdict, and the table gives counts only.
* **Fewer false calls, not better at finding people.** False calls fell from 14 to 0, but the second version said "no helmet" only 3 times in 100 frames, close to never alerting. The single correct call of both versions is a passer-by on the road. Of the 10 cases on the site, the first version found 0 and the second 0. The colour rule found 6 of 11, with 46 false calls.
* 6 of the 14 false calls of the first version were black hard hats, apparently one worker who is also in the training frames. So this does not show that black hats are recognised on other people.
* 9 of the 10 cases that the second version missed are a cloth head covering that it calls a helmet. The 11 cases are 5 people; 7 of them are one worker within about a minute of film.
* By the rule set in advance, the second version does not count as better at finding people without a helmet: that needed more correct calls as well as fewer false ones.
* "Helmet" boxes, precision at least 80% and recall at least 60%: first version 85% and 80%, pass; second version 81% and 92%, pass. Wrong helmet boxes went from 27 to 42 and wrong Person boxes from 20 to 42.
* On the 200 public pictures, AP50 went from 0.81 to 0.80 for helmet and from 0.63 to 0.63 for no_helmet.
<!-- /auto -->

### Third version: a second look at every head

The second version finds most heads but calls cloth head coverings helmets. In the third version the detector only says where a
head is. Each head is cut out, and a second small program decides "hard hat" or "no hard hat": DINOv2-small, a general picture
network that is used unchanged, and a simple trained classifier behind it. On video one head per person is judged once per second,
and the majority of the last 3 seconds decides. The method, the training pictures, three tests and all pass marks were written down
first ([`docs/design.md`](docs/design.md), "Third version").

<!-- auto:third -->
74 frames from Malta (test A), 100 from Haringey film 35 (test B) and 59 photos of people with a cloth head covering (test C). The labels were drafted by AI assistants that had seen no model output and checked by a second AI pass. The author looked at heads without a hard hat: 51 in A (0 wrong), 25 in B (0 wrong), 59 in C (0 wrong).

| Method | A: heads without a hard hat found | B: helmet wearers wrongly called | B: heads without a hard hat found | Calls on things that are not people | Balance of A and B |
|---|---|---|---|---|---|
| Second step (third version) | 239 of 413 (58%) | 5 of 211 (2%) | 20 of 25 (80%) | 20 | 78% |
| Rival: detector trained again on the same pictures | 187 of 413 (45%) | 2 of 211 (1%) | 3 of 25 (12%) | 6 | 72% |
| Second version | 183 of 413 (44%) | 2 of 211 (1%) | 5 of 25 (20%) | 13 | 72% |
| Colour rule (simple method) | 266 of 413 (64%) | 65 of 211 (31%) | 24 of 25 (96%) | 45 | 67% |
| Always alert (simple method) | 337 of 413 (82%) | 194 of 211 (92%) | 24 of 25 (96%) | 74 | 45% |
| Never alert (simple method) | 0 of 413 (0%) | 0 of 211 (0%) | 0 of 25 (0%) | 0 | 50% |

* A, at least 60% found: 239 of 413 (58%), 95% range 51% to 65%, **missed**. The cases are at least 50 people; 28 of 50 were called in more than half of their frames.
* A, at least 15 points more than the rival: **missed**. With the rival's limit moved until it calls as many helmet wearers wrongly in B as the second step, it finds 241 of 413 (58%) in A.
* B, at most 5% of helmet wearers wrongly called: 5 of 211 (2%), 95% range 1% to 4%, pass.
* B, precision and recall for "no hard hat" at least 50%: pass.
* C, at least 70% called "no hard hat": 57 of 58 (98%), pass. The finder by itself sees 34 of these heads, and the second step calls 34 of them. The second version calls 11, the rival 30.
* Better than every other method on the balance of A and B: pass.
<!-- /auto -->

Time per head for the second step:

<!-- auto:headcheck_speed -->
| Way of running it | Median time per head | 95 of 100 heads within |
|---|---|---|
| onnxruntime on the processor | 52 ms | 53 ms |
| openvino on the processor | 43 ms | 44 ms |
| openvino on the built-in graphics | 19 ms | 19 ms |

One computer (11th Gen Intel(R) Core(TM) i7-11370H @ 3.30GHz, 3 threads). Other programs used 1% of the processor just before. One head per person and second is judged.
<!-- /auto -->

### Alerts on the full films: frame by frame, with a timer, with tracking

<!-- auto:alerts -->
Counted with the first version on films 09, 16 and 20. The table shows how many alerts there are, not how many are right.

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
First version: 100 epochs with batch size 8 took 76 minutes and used at most 2.3 GB of a 4 GB graphics card.
<!-- /auto -->

### Do the tests notice mistakes?

<!-- auto:tests -->
70 of 70 deliberate mistakes planted in the code were caught by the tests (`results/mutation_check.json`).
<!-- /auto -->

## Data

- **Training pictures:** [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) by the
  Ultralytics team, CC BY 4.0. 1,000 pictures (800 for training, 200 for validation), 12 classes. The authors say it
  combines human-collected and generated pictures. It does not say which are which, so validation numbers partly
  describe artificial pictures. One validation picture shows the same scene as a training picture with another person in it
  (`results/split_check.json`); it is kept, because the split is the authors'.
- **Videos** from Wikimedia Commons: eight films of a building site in London by Acabashi (CC BY-SA 4.0) and two of building work in
  Mdina, Malta, by Frank Vincentz (CC BY-SA 3.0):

<!-- auto:videos -->
| Film | By | Filmed | Length | Used for | Sampled frames with a person 120 px or taller |
|---|---|---|---|---|---|
| [09](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_09.webm) | Acabashi | 15 Apr 2025 | 11 min | first test, then training | 76% |
| [16](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_16.webm) | Acabashi | 12 May 2025 | 6 min | first test, then training | 76% |
| [20](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_20.webm) | Acabashi | 16 May 2025 | 20 min | first test, then training | 62% |
| [11](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_11.webm) | Acabashi | 24 Apr 2025 | 13 min | second test, then training of the third version | 40% |
| [12](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_12.webm) | Acabashi | 6 May 2025 | 15 min | second test, then training of the third version | 51% |
| [19](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_19.webm) | Acabashi | 14 May 2025 | 13 min | second test, then training of the third version | 43% |
| [malta1](https://commons.wikimedia.org/wiki/File:Malta_-_Mdina_-_Lorenzo_Calleja_ditch_-_Il-Foss_tal-Imdina_%28construction%29_01_%281%29_ies.webm) | Frank Vincentz | not stated | 2 min | test A of the third version | not measured |
| [malta2](https://commons.wikimedia.org/wiki/File:Malta_-_Mdina_-_Lorenzo_Calleja_ditch_-_Il-Foss_tal-Imdina_%28construction%29_02_%281%29_ies.webm) | Frank Vincentz | not stated | 2 min | test A of the third version | not measured |
| [35a](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_35_-_part_one.webm) | Acabashi | 20 May 2025 | 14 min | test B of the third version | not measured |
| [35b](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_35_-_part_two.webm) | Acabashi | 20 May 2025 | 12 min | test B of the third version | not measured |
<!-- /auto -->

<!-- auto:photos -->
- **Photos for the third version:** 812 pictures from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), by Flickr users, listed as CC BY 2.0. 1,500 were drawn at random by their checked labels (hard hat, turban, bandana, cap, knit cap); not all of them still exist. The detector found 2,695 heads in them. An AI assistant looked at every one and removed 634, among them everybody who might be under 18.
- **Test C:** 60 photos of 60 adults with a cloth head covering, from Wikimedia Commons, by 54 uploaders.
<!-- /auto -->

The other two films that were measured are in `results/video_choice.csv`. Films 09, 16 and 20 were the first test and were
then used to train the second version. Films 11, 12 and 19 were the second test and now train the third version. No film was used
to choose a score limit of the first two versions. Pictures and films are not in this repository; `tools/fetch_data.py` downloads them and checks their SHA-256.
Full credits: [ATTRIBUTION.md](ATTRIBUTION.md).

## Run it

Python 3.11, [ffmpeg](https://ffmpeg.org) and, for the stream, [MediaMTX](https://github.com/bluenviron/mediamtx)
(Windows: `winget install bluenviron.mediamtx`).

```bash
python -m venv .venv && source .venv/Scripts/activate      # Linux: .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest                       # tests, no downloads needed

python -m tools.fetch_data             # pictures and films
python -m tools.pick_frames --extract  # the 115 pictures for labelling
python -m tools.label                  # page for checking and correcting labels
python -m tools.train                  # continues by itself after an interruption
python -m tools.run_all                # export, results of the first version, README numbers
```

<!-- auto:to_fetch -->
`tools.fetch_data` downloads about 4.0 GB. The trained weights are not in this repository; training the first version took 76 minutes on a 4 GB graphics card.
<!-- /auto -->

`run_all` covers the first version only. The second version and the second test:

```bash
python -m tools.pick_frames --round 2 --extract
python -m tools.site_windows
python -m tools.train --name ppe_y11n_640_site --epochs 40 --data data/ppe2/train.yaml --start runs/ppe_y11n_640/weights/best.pt
python -m tools.export_model --run ppe_y11n_640_site --weights last.pt --out ppe2.onnx
python -m tools.eval_validation --run ppe_y11n_640_site --weights last.pt --version 2
python -m tools.eval_site_frames --round 2
python -m tools.eval_site_frames --round 2 --model models/ppe2.onnx --version 2
python -m tools.unclear_heads
```

Watch a stream (two terminals), then open http://127.0.0.1:8080:

```bash
python -m tools.camera --film 16
python -m sitecam.run --source rtsp://127.0.0.1:8554/site
python -m sitecam.run                  # or: only the events already recorded, no camera
```

The third version, after the commands above for the second one:

```bash
python -m tools.fetch_openimages           # says what each step transfers; then: labels, credits, pictures
python -m tools.fetch_commons              # the same for the photos of test C; then: list, previews, chosen
python -m tools.draw_frames_3 a            # frames of test A; also: b
python -m tools.export_features --download # DINOv2-small as one ONNX file
python -m tools.found_heads                # heads in the public photos, with the stored review
python -m tools.head_features films        # also: ppe, openimages
python -m tools.train_headcheck            # classifier, limit, development table
python -m tools.rival_pictures             # pictures for the rival detector, then:
python -m tools.train --name ppe_y11n_640_v3 --epochs 40 --data data/ppe3/train.yaml --start runs/ppe_y11n_640/weights/best.pt
python -m tools.eval_third --check         # what is still missing before the three tests can be scored
```

`sitecam.run` uses the first version unless told otherwise. For the second one add
`--model models/ppe2.onnx --thresholds data/thresholds_2.json`. The second look at heads is added with `--headcheck models/headcheck.json`.

## Limits

- Not a safety system. It can miss people, and it only looks for two things.
- "No helmet" does not mean "breaks a rule". Most of the people without a helmet in these films wear a cloth head covering.
  In Great Britain, turban-wearing Sikhs are [exempt from the duty to wear head protection at work](https://www.hse.gov.uk/contact/faqs/sikhs-head-protection.htm).
  The program cannot tell who is exempt and must not guess. This is one more reason why a person decides on every alert.
- The second look at heads knows only "hard hat" and "no hard hat". What kind of head covering somebody wears is never stored or shown.
- The "no helmet" cases come from a handful of people who appear in many frames, so they say little about people in general.
- All results so far come from six films of one site, in daylight, in one country. A fixed wide-angle camera would show people much smaller.
- The films cut and fade between scenes. Each cut ends every track, which a real fixed camera would not do.
- People under 80 px in a 1080p picture are not judged. Gloves, boots and goggles are not judged on video.
<!-- auto:left_out -->
- People whose head could not be judged are left out: 113 of 383 in the first test, 50 of 254 in the second. The first version called 15 of them "no helmet" in the first test. Nobody knows how many of those calls were right. Apart from the "no helmet" heads, no person checked the labels, so recall may look too high.
- Most frames of both tests were drawn from seconds in which a stock person detector saw somebody. That can make recall look better than it is. Share of people found in those frames and in the 20 or so drawn without it: first test 66% and 56%; second test 64% and 65% (first version), 80% and 77% (second version).
<!-- /auto -->
- The blur sometimes hides the helmet as well as the face. Then the picture does not help the person who has to decide.
- A real site would also need rules on who may see the pictures and how long they are kept.

## Licence

Code: [AGPL-3.0](LICENSE), because it uses the Ultralytics library, which has that licence. Author: Wenjie Luo
([LUOaini1213](https://github.com/LUOaini1213)), 2026. Films, pictures and borrowed code keep their own licences.

## 中文摘要

<!-- auto:zh -->
1. 这个程序看工地摄像头的视频流，发现有人几秒钟都没戴安全帽或没穿反光衣，就记一条，附时间和打了码的截图，由人来确认。
2. 断线重连、跟踪、报警规则、网页、导出记录都已做好并测过。模型训练了两版：第一版只用公开图片，第二版加了同一工地的 100 张画面。第三版让检测模型只负责找头，另一个小模型判断是不是安全帽；三组新测试的结果见上文。
3. 两次测试各 100 张，标注由 AI 起草、另一遍 AI 复查，作者只看了所有“没戴安全帽”的头（30 个和 11 个）。
4. 第一次测试“没戴帽”准确率 29%、找出率 40%，没达标。第二次测试误报从 14 次降到 0 次，但第二版 100 张里只说过 3 次“没戴帽”，11 例里两版都只找到 1 例，还不能用来找没戴帽的人。
5. 训练图来自 Construction-PPE（CC BY 4.0，部分是生成的图），第三版另加 Open Images 的照片（CC BY 2.0）；视频来自 Wikimedia Commons（作者 Acabashi 和 Frank Vincentz，CC BY-SA）。
<!-- /auto -->
