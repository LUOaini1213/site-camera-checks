# Design

Written on 25 December 2026, before the safety-gear model was trained and before any accuracy number
existed. Later changes are listed at the end with the date and the reason; the pass marks are not moved.

## Who it is for and what it answers

A site safety officer has cameras and a daily inspection round, but cannot watch the pictures all day (assumption).
The question is: **can a small model on an ordinary PC point out people without a helmet or a high-visibility
vest, rarely enough and correctly enough that a person can check each case?**

The program never decides anything. It proposes a case with a time and a picture; a person presses
"confirmed" or "false alarm", and the list goes into the inspection record as a CSV file.

## Parts

1. **Detector**: YOLO11n (a small object-detection network) fine-tuned on the Construction-PPE pictures
   (PPE: personal protective equipment, such as helmets and vests).
2. **Stream**: a video file is played as an RTSP stream (Real Time Streaming Protocol, what site cameras speak).
   The reader takes 5 frames per second and reconnects by itself.
3. **Tracking**: ByteTrack gives each person a number.
4. **Rule**: a person is reported once after the item has been missing for 3 seconds in a row.
5. **Record**: events with face-blurred pictures in SQLite, a web page to confirm or reject, CSV export.

## Decisions made in advance

| Decision | Value | Why |
|---|---|---|
| Smallest person judged | 80 px tall in a 1920x1080 picture | A helmet is about 1/8 of body height, so about 10 px. Assumption. |
| Detector input on site video | 1280 x 736 | At 640 px wide the smallest helmet would be 3 px. |
| "Several seconds" | 3.0 s in a row at 5 frames per second | One sight of the item ends the run. A gap without evidence longer than 1.0 s ends it too. |
| Same person again | only after 10 s of being seen with the item | |
| Nothing found near the head | "unknown", never "missing" | Fewer false alerts, but real cases will be missed. |
| Score limit per class | the one with the best F1 on the 200 validation pictures | Fixed before the labelled video frames are scored. The video frames are never used to choose anything. |

## How the result is judged

"Pass" means good enough to try with a person checking every case. It does not mean safe to rely on.
The limits are my own judgement (assumption), not a standard.

| # | Measured on | Pass mark |
|---|---|---|
| 1 | 200 validation pictures of the dataset | Every one of the 12 classes is reported. AP50 (average precision at 50% box overlap) at least 0.60 for helmet, vest and Person, and at least 0.40 for no_helmet and no_vest. |
| 2 | 100 labelled frames of real site video | "No helmet" per person: precision at least 0.50 and recall at least 0.50. "Helmet" boxes: precision at least 0.80 and recall at least 0.60. |
| 3 | the full test videos | Tracking gives at most 10% of the alerts that a frame-by-frame rule gives. |
| 4 | three forced stream drops of different kinds | All three recover without help, each within 15 s after the stream is back. |
| 5 | speed on the processor and on the built-in graphics | At least 5 frames per second, including reading the output, at 1280 x 736. |
| 6 | saved pictures | Faces blurred before anything is written to disk. |

- **Too few cases.** If fewer than 20 people without a helmet are labelled, mark 2 gets no verdict for "no helmet".
  The counts are given instead of percentages. This is likely: most people in these videos wear one.
- **What counts as failure.** If a mark is missed, the README says so next to the number. No re-labelling and no new
  choice of frames after the model has been scored.
- **Precision** is the share of reported cases that are right. **Recall** is the share of real cases that are found.

### Simple methods it must be compared with

- For tracking: (a) every frame counts; (b) no tracking, at most one alert per camera every 10 seconds.
- For "no helmet": a colour rule without any learning. It looks at the head part of the person box and calls it
  a helmet if enough pixels are white, yellow, orange, red or blue. Its limit is set on the training pictures.
- If a simple method does as well, the README says so.

### Scoring rules for the labelled frames

- *Per person*: a predicted person is matched to a labelled person at 50% box overlap or more. The helmet state the
  system gives is compared with the labelled one. A labelled person whose head cannot be judged is left out.
  A person the detector does not find counts as a miss if labelled "no helmet". A "no helmet" on something that is not
  a person counts as a false alert.
- *Per box*: precision, recall and AP50 for the five classes. Boxes must overlap by 50% for person and vest, and by
  30% for helmet and bare head. Those are often 10 to 30 px wide, where two pixels of hand movement already cost a
  third of the overlap.
- Predictions on people under 80 px, and inside areas the labeller marked "ignore", are not scored either way.
- 95% ranges come from resampling blocks of 30 seconds of video, because neighbouring frames show the same people.

## Which videos

Wikimedia Commons has a series of a building site at Moira Close, London, by the user Acabashi (CC BY-SA 4.0).
The files are edited films, shot from a higher point outside the site with a zoom camera, **not fixed site cameras**.
They cut, zoom and fade between scenes. That is a limit of this project: a cut ends every track.

`tools/survey_person_height.py` took one frame every 5 seconds from eight films and measured the height of people with
the stock YOLO11n (trained on COCO everyday pictures, no safety gear). Rule: **the three films with the highest share of
sampled frames that show a person at least 120 px tall, not more than one per filming day.** The table is
`results/video_choice.csv`.

| Film | Filmed | Frames sampled | with a person | with a person 120 px or taller | Share | Median height | Used |
|---|---|---|---|---|---|---|---|
| 16 | 12 May 2025 | 72 | 60 | 55 | 76% | 280 px | yes |
| 09 | 15 Apr 2025 | 130 | 102 | 99 | 76% | 235 px | yes |
| 20 | 16 May 2025 | 246 | 158 | 152 | 62% | 315 px | yes |
| 21 | 16 May 2025 | 67 | 36 | 36 | 54% | 332 px |  |
| 12 | 6 May 2025 | 184 | 103 | 94 | 51% | 248 px |  |
| 19 | 14 May 2025 | 152 | 78 | 65 | 43% | 264 px |  |
| 11 | 24 Apr 2025 | 154 | 65 | 62 | 40% | 352 px |  |
| 13 | 9 May 2025 | 79 | 24 | 20 | 25% | 173 px |  |

Film 12, the first idea for this project, came fifth. In 44% of its sampled frames nobody was found at all.

I looked at contact sheets of the films (one small picture every 35 to 40 seconds) before writing this. I had seen that
film 09 shows a concrete pour with some people in dark hats instead of helmets.

## Which 100 frames

Chosen by `tools/pick_frames.py` with a fixed random seed. The safety-gear model is not used and did not exist yet.

1. One picture per second of each chosen film is a candidate.
2. **80 frames**: seconds in which the stock person detector finds somebody at least 120 px tall (score at least 0.35).
   The same number per film, as near as possible, at least 3 seconds apart.
3. **20 frames**: drawn from *all* seconds of the three films, without looking at any detector.
4. 15 reserves, drawn like the 80. One is used only when the labeller marks a frame as unusable (title card, or two
   scenes blended in a fade).
5. All are shown in random order, so stopping early still leaves a fair sample.

**Bias.** The 80 frames leave out seconds in which the stock detector sees nobody. It has the same architecture and the
same starting weights as the safety-gear model, so both tend to miss the same people. Recall on the 80 is therefore
likely too high. The 20 unfiltered frames are there to show how much, and are reported separately. They are few, so
they can only show a large difference.

## Labelling

One person labels all frames with `python -m tools.label`, following the rules in `docs/labelling_rules.md`, before
seeing any model output on these frames. The page shows no predictions. It records the seconds spent per frame.
Until that is done every place for these numbers says "pending". One labeller means there is no measure of how much two
people would agree.

## Not covered

- Night, rain, fixed wide-angle cameras, more than one camera at a time.
- Gloves, boots and goggles on the video: too small to judge.
- Who the person is. No face recognition, no names.

## Changes since the first version

25 December 2026, still before any accuracy number:

- **Frozen picture.** The first version of the reader failed the third stream test. When the connection stays open but
  nothing arrives, OpenCV gives up after 5 seconds, hands out one old picture and reports success. The reader believed
  it and did not notice the break. Now any read that takes 3 seconds or longer counts as a break, and the page shows
  "camera lost" when the last picture is older than 2 seconds.
- **Stream over TCP.** Setting OpenCV's environment variable from Python has no effect on Windows. The reader now also
  sets it in the C library that OpenCV uses.
- **Colour rule, score noise.** Two details were not written down above: a helmet on a person under 80 px is left out
  only if that person was found above the score limit, and the colour rule leaves out green because of the trees.

25 December 2026, after training, before any score on the video frames:

- **Who draws the labels.** The plan above was that one person draws every box. Now an AI assistant (Claude) drafts the
  labels by looking at the pictures, a second AI pass that did not draft them checks them, and the author then goes
  through the frames on the labelling page, corrects what is wrong and confirms each one. The reason is time.
  The drafts are made with `tools/draft_labels.py`: a pixel grid and enlarged crops, no detector. The tested model and
  the stock detector are not used and none of their output is shown to anyone who labels. The same nine rules apply.
  The drafts stay in `data/labels/ai_draft`, so it can be counted how much the author changed. Only frames that the
  author has confirmed are scored as checked by hand. Results must say "labels drafted by AI and checked by the author",
  not "labelled by hand".
- The pass marks, the frames and the scoring rules stay as they are.
- **What the author checks (second change, still before any score on these frames).** The author does not go through all
  100 frames. The author looks at one sheet with every head that the drafts call "no helmet" (30 heads, made by
  `tools/check_sheet.py`) and names the wrong ones. These cases decide the main figure and are the easiest to get wrong.
  All other labels rest on the AI draft and the second AI pass alone. Results must say: "labels drafted by AI and checked
  by a second AI pass; the author checked the 30 no-helmet cases". A "no helmet" that both AI passes missed would not be
  found this way, so recall may look too high.
- The 30 heads belong to far fewer people: the same few workers appear in many frames. The figures say how the program
  does on these scenes, not on workers in general.

## Second version of the detector

Written on 25 December 2026, after the first version missed its pass mark and before any of the steps below.

**Question.** The first version learned from public pictures only. On real site video it takes black hard hats for hair
and a cloth head covering for a helmet. Does training on a few labelled frames of the same site repair that?

**What changes.** Only the training pictures. The network, the input size, the rules, the tracking and the scoring stay.

- The 100 labelled frames of films 09, 16 and 20 are now training pictures. They can no longer be used as a test.
- Each frame is cut into windows of 960 x 960 pixels around the labelled people (`tools/site_windows.py`). Shrunk to 640,
  a window shows people at the size at which the detector sees them in a full picture. "Ignore" areas are painted grey.
  Every window is used twice, and a window with a "no helmet" case four times, because these cases are rare.
- Training starts from the weights of the first version: 40 epochs on the 800 public pictures and the windows together,
  other settings as before. **The last epoch is used.** No epoch is picked, because the 200 validation pictures are public
  pictures and would favour an epoch that has learned little about the site.
- The score limits follow the same rule as before: best F1 on the 200 validation pictures.

**New test.** 100 frames and 15 reserves from three films that were not used for anything but the height survey: 11, 12
and 19. They are drawn by the same rules as the first 100, with seed 20261226. The labels are made the same way: drafted by
an AI assistant without any detector, checked by a second AI pass, and the author looks at every "no helmet" case. The
labelling is finished before either version is run on these frames.

**What is compared.** Both versions, each with its own limits, and the colour rule, on the same 100 new frames.
The pass marks are the same: "no helmet" precision and recall at least 50%, "helmet" boxes at least 80% and 60%.
The second version counts as better only if precision and recall for "no helmet" are both higher than for the first
version on these frames. The accuracy on the 200 public pictures is reported too, to show what was lost there.
Fewer than 20 "no helmet" cases: counts only.

**What this can and cannot show.** The new films show the same building site, filmed by the same person, and some of the same
workers can appear. So the test answers: "does it help to label some pictures of *your own* site first?" It does not say how
well the program does on another site.

If the second version misses the marks as well, the README says so. There is no third version on these frames.

## Notes added after an independent review

Written on 25 December 2026, after both tests. An AI assistant that had not worked on the project scored both tests again with
its own program and got the same counts. These points were missing above. They change no number.

- **Which helmet belongs to which person** was only in the code (`sitecam/associate.py`). The centre of a helmet or head box
  must lie in the top 35% of the person box, or up to 10% above it, and at most 10% of the width beside it. For a person who is
  bent over (box nearly as wide as tall) the whole box counts. If two people qualify, the one whose head is expected closer
  gets it. If one person has several head boxes, the strongest decides.
- **Labels were not always made from one picture alone.** For a few heads (frames m16_0202, m20_0606, m09_0516 and m09_0428)
  the AI passes also looked at frames a few seconds earlier or later. The detector sees only the one frame.
- **Gaps in the training windows of the second version.** 21 partly visible people at the edge of a window have no label there. 138 of
  the 471 person boxes have no head label, because the head could not be judged. The training treats such heads as background,
  which teaches the detector to stay silent about unclear heads.
- **Heads that cannot be judged** are left out of the scores. `tools/unclear_heads.py` counts how often each version said
  "no helmet" about them.
