# Site camera checks

This program watches the camera of a building site and points out people who seem to wear no hard hat or no high-visibility vest. Each case comes
with a time and a picture with blurred faces. A person looks at it and confirms or rejects it.

<!-- auto:intro -->
**It finds about 8 of 10 heads without a hard hat and wrongly calls about one in 28 people who wear one.** The fifth version was tested once, on 225 frames from 18 films that it had never seen. It found 290 of 370 heads without a hard hat (78%) and wrongly called 16 of 443 helmet wearers (3.6%). All five marks that were set in advance are met.

**Where it fails.** 64 of the 80 missed heads belong to people the program did not find at all, most of them half hidden by others or by things. On a street in New York it found 15 of 31, in a crowd at night 9 of 22. In other places more than 5% of the helmet wearers may be called: the 95% range goes up to 6.4%. The test looks at single moments in edited films. How many alerts are right on a fixed camera over days has not been measured. It is an aid for somebody who checks, not a safety system.
<!-- /auto -->

![Two workers on a scaffold; the program says "no hard hat" about the left one and "hard hat" about the right one](docs/img/example.jpg)

*One frame of the test, with what the program says; it was right about both. Heads blurred, boxes drawn. From
[Démontage d'échafaudage](https://commons.wikimedia.org/wiki/File:D%C3%A9montage_d%27%C3%A9chafaudage.ogv) by Coyau,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); this picture has the same licence.*

## The test

18 films from Wikimedia Commons, chosen from still pictures. A program drew the frames, and nobody looked at them before. The marks, the way of counting and the
files of the program were fixed first, then everything was scored once. The plan with its dates is in [docs/design.md](docs/design.md).

<!-- auto:fifth_marks -->
| Mark, set in advance | Result with three looks | 95% range | From one single frame |  |
|---|---|---|---|---|
| at least 60% of the heads without a hard hat found | 290 of 370, 78.4% | 61 to 86% | 290 of 370, 78.4% | met |
| at most 5% of the helmet wearers wrongly called | 16 of 443, 3.6% | 1.3 to 6.4% | 16 of 443, 3.6% | met |
| at least 10 points more found than the third version, range above zero | 12.7 points | 6 to 31 | 20.5 points | met |
| at most 10 calls per 100 frames that fit no labelled person | 4.0 |  | 2.2 | met |
| at least 5 pictures per second for the whole program, ten minutes on a laptop | 8.9 | single minutes 4.1 to 15.2 |  | met |
<!-- /auto -->

"Three looks" means: a person is judged up to three times within two seconds, and more than half of the looks must say "no hard hat". The older versions on the same
frames, also with three looks:

<!-- auto:fifth_compare -->
| On the same frames | Heads without a hard hat found | Helmet wearers wrongly called | Calls that fit no labelled person | Counted as in the fourth test: found / wrongly called / fit nobody |
|---|---|---|---|---|
| **Fifth version** | 290 of 370 (78%) | 16 of 443 (4%) | 9 (4 per 100 frames) | 286 / 15 / 9 |
| Fourth version | 301 of 370 (81%) | 55 of 443 (12%) | 18 (8 per 100 frames) | 298 / 65 / 19 |
| Third version | 243 of 370 (66%) | 28 of 443 (6%) | 16 (7 per 100 frames) | 205 / 32 / 14 |
| Always alert (simple method) | 306 of 370 (83%) | 340 of 443 (77%) | 49 (22 per 100 frames) |  |
| Never alert (simple method) | 0 of 370 (0%) | 0 of 443 (0%) | 0 (0 per 100 frames) |  |
<!-- /auto -->

The fourth version finds a few heads more, but calls three times as many helmet wearers.

**What went wrong,** looked at one by one ([list](docs/fifth_test_errors.json)), and what the tables do not show:

<!-- auto:fifth_notes -->
* **People it does not find.** Of 64 such misses 21 are mostly hidden by other people and 21 partly by a digger shovel, a barrier or scaffold poles. 8 are small, 8 were taken together with a neighbour, and 4 stood in plain view.
* **Heads it takes for hard hats.** 16: 7 caps, 5 with short or smooth hair, 4 times one worker who bends down.
* **Wrong calls on helmet wearers.** 16: 4 helmets at the edge of the picture, 4 very small or blurred, 3 on bent heads, 2 in the shade, 1 half covered by ear muffs, and 2 times the program looked at another place. The range goes up to 6.4%, so other films could give more than the 5% allowed.
* **Uneven films.** One film, a tent put up by volunteers, gives 156 of the 370 heads. Without it 155 of 214 are found (72%). If every person counts once, it is 69% of the heads and 3.9% of the helmet wearers.
* **Close views are left out.** Frames were passed over when a head was taller than 15% of the picture, 585 of the 938 seconds that were looked at. The program does not judge such heads, but says so.
* **The counting is easier than in the fourth test.** Counted in the new way, the fourth version would have had 10 calls per 100 frames that fit nobody there, not 31. That is why the versions stand side by side above.
* **Labels.** AI assistants that had seen no output of a model drew the boxes and judged the heads. A second AI pass checked every picture. The author looked at a sheet of all 91 people without a hard hat and named none wrong. Nobody but the assistants checked the helmet wearers.
<!-- /auto -->

<details><summary>Every film on its own</summary>

<!-- auto:fifth_films -->
| Film | Frames scored, of planned | Heads without a hard hat found | Helmet wearers wrongly called | Calls that fit nobody | Fourth version: found / wrongly called |
|---|---|---|---|---|---|
| Tent frame, Äänekoski, Finland | 20 of 20 | 135 of 156 (16 people) |  | 0 | 141 / 0 |
| Street works, Paris | 15 of 16 | 55 of 70 (16 people) | 0 of 3 (1 person) | 0 | 61 / 0 |
| Street works, Ljubljana | 19 of 20 | 39 of 48 (9 people) |  | 8 | 37 / 0 |
| Street, New York | 9 of 9 | 15 of 31 (11 people) | 0 of 45 (6 people) | 0 | 15 / 1 |
| Street at night, New York | 7 of 9 | 9 of 22 (18 people) | 0 of 10 (3 people) | 1 | 9 / 3 |
| Scaffold, Paris | 20 of 20 | 17 of 17 (1 person) | 0 of 20 (1 person) | 0 | 17 / 1 |
| School repair, Indonesia | 10 of 18 | 10 of 11 (8 people) |  | 0 | 10 / 0 |
| Subway site, Manila | 2 of 15 | 6 of 10 (9 people) | 0 of 33 (27 people) | 0 | 7 / 2 |
| Tram works, Saint-Étienne | 20 of 20 | 2 of 3 (1 person) | 1 of 33 (3 people) | 0 | 2 / 4 |
| House demolition, Kolkata | 3 of 15 | 2 of 2 (2 people) |  | 0 | 2 / 0 |
| Bamboo scaffold, Hong Kong | 20 of 20 |  | 0 of 59 (5 people) | 0 | 0 / 5 |
| Station site, Quezon City | 11 of 20 |  | 2 of 59 (25 people) | 0 | 0 / 6 |
| Concreting, Cologne | 20 of 20 |  | 4 of 51 (11 people) | 0 | 0 / 7 |
| Building site, Tampere, Finland | 17 of 20 |  | 3 of 40 (7 people) | 0 | 0 / 11 |
| Bridge, Santos, Brazil | 15 of 20 |  | 3 of 32 (19 people) | 0 | 0 / 10 |
| City archive, Cologne | 4 of 20 |  | 0 of 28 (12 people) | 0 | 0 / 2 |
| Chernobyl, Ukraine | 8 of 20 |  | 2 of 17 (6 people) | 0 | 0 / 2 |
| School, Palawan, Philippines | 5 of 18 |  | 1 of 13 (8 people) | 0 | 0 / 1 |
<!-- /auto -->

</details>

## How it works

```mermaid
flowchart LR
  A[Camera stream] --> B[Reader: 5 frames per second, reconnects]
  B --> C[Two networks find people, heads, vests]
  C --> D[Second step judges each head: hard hat or not]
  C --> E[Tracking gives each person a number]
  D --> F{No hard hat in most looks of 3 s?}
  E --> F
  F -->|once per person| G[Event with blurred picture]
  G --> H[A person confirms or rejects]
  H --> I[CSV inspection record]
```

- **Finding people and heads.** YOLO11n, a small network trained here, finds people, helmets, bare heads and vests. YOLO11n-pose, a published network for people and points
  on their bodies, adds people that the first one misses and says where the head is.
- **Judging heads.** DINOv2-base, a published picture network, turns the cut-out of a head into 1,536 numbers. A small classifier trained here says "hard hat", "no
  hard hat" or "not a head". A head taller than 15% of the picture is "too close to judge".
- **Deciding.** Every tracked person is judged once per second. The program speaks up when more than half of the looks of the last three seconds say "no hard hat", at
  the earliest after three seconds and with at least three looks. The test above decides after two seconds, and with fewer looks if there are no more. The vote itself
  is **not tested** on video: a still thing that is taken for a person can pass it.
- **Vests** count as missing after three seconds in a row without one. This part has not changed since the first version.
- **Pictures** are blurred before they are written to disk. A person that both networks miss stays sharp.

## Run it

Python 3.11, [ffmpeg](https://ffmpeg.org) and, for the stream, [MediaMTX](https://github.com/bluenviron/mediamtx)
(Windows: `winget install bluenviron.mediamtx`).

```bash
python -m venv .venv && source .venv/Scripts/activate      # Linux: .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m tools.get_models             # downloads 353 MB and makes four files in models/, 370 MB
python -m sitecam.run --source rtsp://127.0.0.1:8554/site  # then open http://127.0.0.1:8080
```

- `tools.get_models` takes the two networks trained here from [weights/](weights/README.md) and fetches the published ones from their makers: YOLO11n-pose from
  Ultralytics (6 MB, AGPL-3.0) and DINOv2-base from Hugging Face (346 MB, Apache-2.0). It checks each file by its SHA-256.
- `--runtime openvino-GPU.0` uses the built-in graphics of an Intel processor. The speed above was measured that way. On the processor alone it is slower, and nobody has
  measured by how much.
- The fourth version is lighter and was twice as fast: `python -m tools.get_models --version 4`, then add `--headcheck models/headcheck_4.json`.
- Without a camera: `python -m sitecam.run` opens the event page, and `python -m tools.camera --film 09` plays a film as a camera (after `tools.fetch_data`).
- `python -m pytest` runs the tests without any model or film.

[docs/reproduce.md](docs/reproduce.md) lists every command for downloading, training and scoring.

## Five versions

<!-- auto:versions -->
| Version | What was new | Test, scored once | Heads without a hard hat found | Wrong calls | Marks |
|---|---|---|---|---|---|
| 1 | detector trained on public pictures | 100 frames, one site in London | 12 of 30 (40%) | 29 heads | missed |
| 2 | plus 100 labelled frames of that site | 100 other frames of the site | 1 of 11 (9%) | 0 heads | too few cases |
| 3 | a second network judges every head | two films from Malta; a new London film | 239 of 413 (58%); 20 of 25 (80%) | 5 of 211 helmet wearers (2%) in London | four of six met |
| 4 | a third network finds more people | 120 frames, six places | 64 of 78 (82%) | 46 of 522 helmet wearers (9%); 31 calls per 100 frames that fit nobody | three of five met |
| **5** | a larger picture network, trained with darkened and blurred copies; three looks | 225 frames, 18 films | 290 of 370 (78%) | 16 of 443 helmet wearers (4%); 4 calls per 100 frames that fit nobody | all five met |
<!-- /auto -->

**The fourth test missed two of its five marks:** too many wrong calls on helmet wearers and too many calls that fit nobody. That led to the fifth version. All tests with their
misses are in [docs/versions.md](docs/versions.md), every table in [docs/results.md](docs/results.md).

Also measured:

<!-- auto:other -->
* **Stream drops.** The stream was broken in 3 ways, once each. The program recovered every time, at the latest 3.6 seconds after the stream was back (mark: 15 seconds).
* **Fewer repeats.** On three films of the first site the first version gave 4,710 "no helmet" alarms frame by frame, 154 with a 10-second timer and 58 with tracking and 3 seconds in a row (mark: at most a tenth of the first number). This counts alerts, not how many are right.
* **Speed of the second step.** 52 ms per head on the processor and 19 ms on the built-in graphics of one laptop. The speed of the detector itself is **not measured yet**.
* **Tests.** 201 of 201 mistakes planted in the code on purpose were caught.
<!-- /auto -->

Every number on these pages is written by a program from the files in `results/`; a test fails if they differ. Causes of errors were judged by eye by AI assistants.

## Limits

- Not a safety system. It misses people, and it only looks for two things.
- **"No hard hat" does not mean "breaks a rule".** Some people may wear a cloth head covering instead. In Great Britain, turban-wearing Sikhs are
  [exempt from the duty to wear head protection at work](https://www.hse.gov.uk/contact/faqs/sikhs-head-protection.htm). The program cannot tell who is exempt and must
  not guess. This is one more reason why a person decides on every alert.
- What kind of head covering somebody wears is never stored or shown.
- The films are edited and mostly filmed by hand, nearly all by day. Only a few come from a camera that does not move.
- People under 80 px in a 1080p picture are not judged. Gloves, boots and goggles are not judged either.
- The blur sometimes hides the helmet as well as the face. Then the picture does not help the person who has to decide.
- A real site would also need rules on who may see the pictures and how long they are kept.

## Who made it, and licences

Built by [LUOaini1213](https://github.com/LUOaini1213) with [Claude Code](https://claude.com/claude-code), 2026. AI assistants wrote most of the code, drafted and checked the labels and
looked at the errors. Code: [AGPL-3.0](LICENSE), because it uses the Ultralytics library, which has that licence. Films, pictures, networks and borrowed code keep their own
licences, listed in [ATTRIBUTION.md](ATTRIBUTION.md). No training picture and no film is in this repository.

## 中文摘要

<!-- auto:zh -->
1. 这个程序看工地摄像头的视频流，发现有人没戴安全帽或没穿反光衣，就记一条，附时间和打了码的截图，由人来确认。
2. 第五版在 18 段没见过的影片、225 张画面上测了一次：370 个没戴安全帽的头找到 290 个（78%），443 个戴了帽的人错报 16 个（3.6%），每 100 张画面有 4 次报警对不上任何人；笔记本电脑上每秒处理 8.9 张。事先定的五条线都到了。
3. 漏掉的 80 个头里，有 64 个是程序根本没找到那个人，多半是被别人或东西挡住了。纽约一条街上只找到 15/31，夜里人群中只找到 9/22。错报率的 95% 区间上端是 6.4%，换一批影片有可能超过 5%。离镜头太近的画面没有放进测试。
4. 第四版上次测试错报了 46/522 个戴帽的人，五条线有两条没到。在这次同样的画面上，它多找到 11 个头，但错报 55 个，第五版是 16 个。
5. 标注由 AI 起草、另一遍 AI 复查，作者看过全部 91 个没戴安全帽的人。测的是影片里的瞬间，固定摄像头连着看几天会报对多少，还没有测过。它只能帮人检查，不能当安全系统用。
6. 代码主要用 Claude Code 写成。影片来自 Wikimedia Commons，作者和许可见 ATTRIBUTION.md。训练图片和影片都不在仓库里，自己训练的两个小模型在 weights/，另外两个公开的模型由 tools/get_models.py 从官方地址下载。
<!-- /auto -->
