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

## Third version: a second look at every head

Written on 25 December 2026, before the second step is trained, before the new pictures are fetched and before any new
frame is drawn, labelled or scored.

**Question.** Version 2 finds the heads but names them wrongly: it calls cloth head coverings helmets. Does it help to cut out
every head it finds and let a second, small program decide "hard hat" or "no hard hat"? And does that work better than
training the detector again on the same pictures?

**What was known when this was written.** The author's AI assistant tried the idea on films 11, 12 and 19 before this text
existed. A classifier of the kind described below, trained on the public pictures and films 09, 16 and 20, found 5 to 9 of the 11
heads without a hard hat and wrongly called 3 to 8 of 193 helmets, depending on the limit. The lower limits were read off
afterwards. So those films cannot serve as a test of the third version. The films of the new tests were chosen from
small preview pictures. No model has been run on them.

### The two steps

1. **Finder: detector version 2, unchanged**, with its own score limits. For each person it finds, the strongest helmet or bare-head
   box above its limit says where the head is. What the detector calls that head is ignored.
2. **Second step.** The head is cut out. DINOv2-small, a general picture network by Meta (licence Apache-2.0), turns the cut-out
   into 768 numbers (its summary value and the mean over all picture parts, scaled to length 1). The network is used as it is; it
   is not trained further. A logistic regression, the simplest kind of trained classifier, turns the numbers into a score from
   0 to 1 for "no hard hat".

CLIP, another general network, is not used, because its model card rules out surveillance.

**How a head is cut out.** Helmet boxes hold only the shell, bare-head boxes the whole head. The cut must not give away
which kind of box it came from. So it uses only the top, the middle and the size of the box: size = the larger of the width and
three quarters of the height. The cut is a square 1.8 times that size, centred sideways on the box, starting a quarter of
the size above its top. Parts outside the picture repeat the edge pixels. The square is scaled to 224 x 224 pixels.

**Head sizes.** In the labelled frames heads are 12 to 151 px wide, half of them under about 45 px. Public photos show far larger
ones. So a head from a public photo is first shrunk to a random size between 20 and 120 px (never enlarged), and heads under 20 px in
public photos are left out. Heads from the films keep their size. In use, a head under 12 px is not judged.

**No cut-out, no judgement.** If the finder sees a person but no head, the state stays "unknown", as before.

**On video** one head per person is judged once per second. After the first 3 seconds, a person is reported when the judgements of
the last 3 seconds number at least three and more than half of them say "no hard hat". The person can be reported again only after
10 seconds without such a majority. The vest keeps its old rule. The tests below score single frames, one judgement per person,
so they do not measure this vote.

### Training pictures

- **All 200 labelled frames of films 09, 16, 20, 11, 12 and 19.** All six films are now training data and can never again
  be a test. Their labels were drafted by an AI assistant and checked by a second AI pass; the author looked only at the
  "no helmet" heads. They hold 433 helmets and 41 heads without one, and those 41 belong to few people.
- **Heads from the 800 training pictures of Construction-PPE**, cut at the boxes that came with the dataset. Its 200 validation
  pictures stay out.
- **About 1,500 pictures from Open Images V7** (photos by Flickr users, listed as CC BY 2.0) that carry a label checked by a person: 500 with "hard
  hat", 400 "turban", and 150 each of "knit cap", "beanie", "baseball cap" and "bandana", drawn at random with seed 20261227.
  Pictures that also carry a label for a child are left out. Detector version 2 finds the heads (score at least 0.10). The label of the picture gives
  the class. Then every cut-out is looked at on numbered sheets, and wrong, unclear or childlike ones are removed.
- Every head is used three times: as cut, mirrored, and with the square moved and scaled by up to 10%, because a detector never
  draws a box exactly like a labeller. Heads from the films count three times as much as public ones, and the two classes
  are weighted so that both count the same in total. The strength setting of the regression is C = 10. These values come
  from the trial and are not tuned.

**The limit.** One film at a time is left out. The classifier is trained on everything else and judges the heads that the finder cuts out
of the left-out film. With the scores of all six films together, the limit is the lowest value from 0.01 to 0.99, in steps of
0.01, at which at most 5% of the helmet wearers are called "no hard hat". Then the classifier is trained once more on
everything and keeps that limit. This leave-one-out result is **development, not a test**: the films show one site, workers appear in
several films, the limit is chosen on the same scores, and the finder has seen films 09, 16 and 20 in its own training. To show how much
the choice of the limit flatters the result, it is also given with the limit for each film chosen on the other five.

### What it is compared with

- **The rival: detector version 3.** The same network as version 2, trained for 40 epochs from the weights of version 1 on the same pictures as the
  second step: the 800 public pictures, windows from all 200 frames made as for version 2, and the Open Images pictures. In those, the
  heads carry the class checked on the sheets, removed heads are painted grey, and people and vests are boxed by version 2, because
  nobody has labelled them. The last epoch is used. Its score limits follow the old rule: best F1 on the 200 validation
  pictures.
- **Version 2 as it is.**
- **Three methods that learn nothing:** the colour rule, "never alert", and "always alert", which reports every person the finder sees.

### Three tests

No picture of these tests is used for training, for the limit or for any other choice.

**A, the main test: another site, another country.** Two films of building work in the Mdina ditch in Malta, by Ies on Wikimedia
Commons (CC BY-SA 3.0, 1920 x 1080, together 230 seconds). One frame every 3 seconds from the start of each film, leaving out frames in a
fade.

**B, the guard against false calls: the known site.** 100 frames and 15 reserves of Haringey film 35, parts one and two (Acabashi, CC BY-SA 4.0).
They are drawn at random from all full seconds outside fades, at least 3 seconds apart, with seed 20261227. The film has only 1024 x 576 pixels.
Its frames are enlarged to 1920 x 1080, so that all sizes in this text keep their meaning. Some of the workers can be
the same as in the training films.

**C, cloth head coverings: 60 photos of 60 different adults** from Wikimedia Commons who wear a cloth head covering. Candidates come from
categories named after garments or after building work, never after a religion or a people. At most one photo per uploader where possible, and only photos
under a free licence. Each is shrunk so that the head is 30 to 60 px wide (random, fixed seed). These are portraits and the finder was made
for whole people on a site. So the mark applies to the second step on heads boxed by the labeller. How many of the heads the
finder sees by itself, and what the detectors say about them, is reported next to it.

**Fades.** No detector helps to draw frames. A program compares small grey copies of the film taken 0.4 seconds before and after
each moment. The moment is in a fade if the two differ by more than 15 grey levels on average and the picture in between is almost their mean
(off by less than a quarter of that difference). Frames up to 0.6 seconds from such a moment are left out. The numbers were set on films 11 and 16.
A title card or a fade that slips through is marked "unusable" by the labeller.

**Labels.** The nine labelling rules stay. The labels are drafted by AI assistants that have seen no model output, checked by a second
AI pass, and committed before anything is scored. The author looks at a sheet with one picture of every person without a hard
hat in A, every "no helmet" head in B and all heads in C, and names the wrong ones. Results must say so.

**Counting people.** In A the labeller also gives every person a number, going by clothing, build and place. Someone who may be the
same person as in another scene or in the other film gets the same number. So the number of people is a lower bound.

**Near-copies.** Before training, every picture of C and every frame of A and B is compared with every training picture (256 yes/no answers per picture,
as in `tools/check_split.py`). Pairs that differ in fewer than 40 answers are looked at. If a test picture shows the same
photograph as a training picture, the training picture is removed.

### Pass marks

Heads count as before: people at least 80 px tall whose head could be judged. A person or head the finder misses counts as missed.

| Test | Mark | Too few cases |
|---|---|---|
| A | finds at least 60% of the heads without a hard hat, and at least 15 percentage points more than detector version 3 | fewer than 30 cases or fewer than 12 different people: counts only, no verdict |
| B | calls at most 5% of the helmet wearers "no hard hat" | fewer than 60 helmet wearers: counts only, no verdict |
| B | precision and recall for "no hard hat" at least 50% each | fewer than 20 cases: counts only, no verdict |
| C | calls at least 70% of the heads "no hard hat" | fewer than 40 photos: counts only, no verdict |

**It must also beat the others.** For every method, take the share of cases found in A and the share of helmet wearers left alone in B, and average the
two. "Never alert" gets 50% and "always alert" little more. The second step must be higher than version 2, version 3 and the three
simple methods.

- Precision on A is reported but is not a mark. Most people there wear no hard hat, so "always alert" would score well.
- Version 3 and the second step may sit at different points between "finds more" and "calls more helmets wrongly". So the share version 3 finds in A
  is also given with its limit moved until it calls as many helmet wearers wrongly in B as the second step does. This is information, not a mark.
- 95% ranges come from drawing people with replacement in A, and blocks of 30 seconds in B.
- If a mark is missed, the README says so next to the number. After scoring, neither the training nor the limit is changed for these tests.
  The next idea would be a detector at 960 px, and it would need new test pictures.

### Rules about people

- The class is "no hard hat". The program never stores or shows what kind of head covering somebody wears: not in an event, not on
  the page, not in the CSV file.
- Nobody's religion or origin is guessed, by the program or in the labels.
- "No hard hat" is not a breach of a rule. The note on the exemption for turban-wearing Sikhs (Health and Safety Executive, Great
  Britain) stays in the README, and a person decides on every case.
- Pictures of children are left out of training and tests.
- No picture of a person is stored in this repository. For the public photos it holds a list with author, licence and page.

### Notes while preparing the third version

Written on 25 December 2026, after the classifier was trained and before any frame of the three new tests is labelled or
scored. The rules, the limit rule and the pass marks above are unchanged.

- **Fewer public photos than planned.** Of the 1,500 drawn photos 208 are no longer there: their authors have taken them down.
  Detector version 2 found heads of at least 20 px in 949 of the rest. After every cut-out was looked at, 2,061 heads in 812 photos
  are left (`data/openimages_review.json`). 634 were removed: no head, too blurred, two heads in one cut-out, paintings, toys,
  helmets nobody wears, bicycle, motorcycle, soldiers' and skating helmets, and anybody who might be under 18.
  The second step sees only the kept cut-outs. In the rival's pictures the removed heads are painted grey.
- **What counts as a hard hat in the public photos:** building-site helmets, and also helmets of firefighters, climbers, miners and
  forest workers. A person in one of those should not be reported.
- **Drawn photos with both a hard-hat label and a cloth-covering label were left out before the draw**, because the label does
  not say which head is which.
- **"Helmet wearers" in the rule for the limit** are those whose head the finder cut out. People without a cut-out cannot be
  called at all, and counting them would make the limit look better.
- **Test A has 74 frames, test B 100 and 15 reserves.** No near-copy of a training picture was found in any test (`results/copies_check.json`).
- **Test C** has 24 photos from the turban category, 12 headscarves, 13 keffiyehs and 11 people at building work. 15 of the last were
  wanted, but only 11 were usable. The photos were chosen on sheets with small previews; the list with every refusal is
  `data/commons_review.json`. Each photo is stored in the middle of a grey 1920 x 1080 picture, so that the labelling tools fit.
- **Who has seen the test pictures.** The AI assistant that prepared the classifier chose the photos of test C and saw one overview of the
  Malta frames with pictures 160 pixels wide, to check that they were cut out correctly. This was after the rules were fixed. No detector and no
  classifier has been run on any of these pictures.
- **Start check of the rival.** Two epochs on its 2,352 training pictures took about 66 seconds each and 2.2 GB of the graphics card.
  Those weights were thrown away. The full training starts again from the weights of version 1.
- **Numbers with 16 bits.** On the built-in graphics OpenVINO uses 16-bit numbers by default. The picture network then gives
  wrong results without any error message. It is now run with 32 bits, and the export stops if the numbers differ from PyTorch.

**Notes from the labelling, before scoring.** One photo of test C was left out because the person could not be told to be an adult; 59 remain.
In A, one worker wears a yellow baseball cap that looks like a hard hat from the side. One frame from behind shows the opening above
the strap. Because a judgement must rest on one frame alone, the side views are "cannot tell" and are not counted. In B, one frame
showed two scenes at once and was replaced by the first reserve.

### Notes after scoring

Written on 25 December 2026, after the tests were scored once and an AI assistant that had not worked on this version repeated the
scoring with its own program. No label, limit, model or count was changed.

- **Number 49.** The author named no head wrong and could not judge number 49, without saying on which sheet. So number 49 of A (one
  person, two frames) and number 49 of C are both "cannot tell". Keeping them would change no mark: A would be 240 of 415 and C
  58 of 59.
- **Test C has 58 photos, not 60.** One was left out because the person may not be an adult, one because of the author's check.
- **The worker in the yellow cap** (number 47 in the labels of A). The 14 side views that are "cannot tell" were decided before scoring.
  The second step called none of them. Counted as cases, the result would be 239 of 427 (56%), which also misses the mark. Similar side views of
  another worker in such a cap (number 9) were labelled "no hard hat". That is inconsistent, but it does not flatter the result.
- **The rival's limit.** Its lowest limit in the search is 0.01. There it calls 3 helmet wearers in B, fewer than the 5 of the second step. So the
  two could not be compared at the same number of wrong calls. At that limit it finds as many heads in A as the second step.
- **The film with one man.** In B 23 of the 25 heads without a hard hat belong to one surveyor. The marks for B asked for 20 cases, but not
  for a number of people. A later test should ask for both, as A does.
- **The vote over 3 seconds** has not been tested, neither here nor elsewhere. The tests score single frames.
- **One frame, two ways of pairing.** When two found boxes fit one labelled person, the stored program gives the person to the box with the
  higher score. With the best overall pairing one more head in A counts as found (240 of 413). No mark changes.
- **The list of refused photos** for test C was shortened: only their numbers and the reasons are kept.

## Fourth version: finding more people and more heads

Written on 26 December 2026, before any film of the new test is fetched, before a frame is drawn or labelled, and before the
second step is trained again.

**Question.** Version 3 missed its mark on a new site: it found 239 of 413 heads without a hard hat (58%, mark 60%). Of the 174
misses, 76 were people the finder did not see and 72 were heads it did not see. Does a second small network that looks for people
and their faces repair this on sites nobody has used yet, without more false calls?

**What was known when this was written.** The Malta frames and film 35 are used up and are development material from now on. On
them several repairs were tried. A larger picture made it worse (53%), overlapping tiles helped little (63 to 66%) for four to
eight times the work, and taking the upper part of the person box wrongly called 6% of the helmet wearers on film 35. The design
below found 317 of 413 heads in Malta (77%) and 23 of 25 on film 35, and wrongly called 4 of 50 and 7 of 211 helmet wearers.
Its limits were chosen on these same frames, so 77% is not a result, only the reason to go on.

### The changes

1. **People.** YOLO11n-pose (Ultralytics, AGPL-3.0, trained on COCO, used as published) runs at 1280 x 736 and gives people with a
   score of at least 0.35. People that only detector version 2 finds are added.
2. **Heads.** The head box of detector version 2 at a limit of 0.10. If there is none, the head is placed from the face points of the pose
   network with a score of at least 0.5. If there is neither, the state stays "unknown".
3. **Second step.** The same recipe as in version 3, trained again with the labelled heads of Malta and film 35 added as film heads. The
   limit follows the same rule (at most 5% of helmet wearers wrongly called when one film at a time is left out). The two Malta films
   are left out together, and so are the two parts of film 35.

Vests, tracking and the 3-second vote stay as they are.

### What it is compared with, on the same frames

- version 3 as published;
- version 3 with only the two finder limits lowered (person 0.25, head 0.05), the cheapest repair;
- the new finder with the old second step, to see which of the two changes does the work;
- "never alert" and "always alert".

The main entry is the new finder with the new second step, whatever the others reach.

### The new test

Six films from six places outside the United Kingdom and Malta, chosen from still previews only: school rebuilding in Indonesia
(2025), a timber-frame barn in Germany (1997), a building site in China (2021), a school repair in Moldova (2017), a station platform in
Japan (2021) and a concrete slab in Korea (2024). No model has been run on them.

- **Frames.** 20 from each film, evenly spaced over its length, leaving out titles, fades and pictures without people; at least 3 seconds apart.
  Each is scaled to fit into 1920 x 1080 without changing its shape, and the rest is filled with grey.
- **Labels** are drafted by an AI assistant and checked by a second AI pass, without seeing any output of a model. The author looks at
  sheets of the heads marked "no hard hat". People get a number, so that it is known how many different people there are.
- **Enough cases** means at least 30 heads without a hard hat from at least 12 people, and at least 60 helmet wearers from at least 15
  people. If there are fewer, 20 more frames per film are drawn halfway between the first ones and labelled before anything is scored. If that is
  still not enough, counts are given and no percentages.
- **One person must not decide the result.** Next to the share of all heads, a share is given in which every person counts once. If
  one person makes up more than 20% of the cases, that second share is the one held against the mark.
- Everything is scored once, in the number format that the program itself uses.

### Pass marks

1. at least 60% of the heads without a hard hat found;
2. at most 5% of the helmet wearers wrongly called;
3. at least 10 points more found than version 3 on the same frames, with a 95% range above zero (drawn again by film and stretch of time);
4. at most 10 calls per 100 frames that fit no labelled person;
5. at least 5 pictures per second for the whole program over 10 minutes on the laptop (Iris Xe), with nothing else running.

The 60 photos of cloth head coverings are repeated as a check that nothing got worse. They have been scored before, so they are not a
new test. If a mark is missed, it is reported as missed, and the cause is looked for on development material.

### Change before anything was drawn or labelled (26 December 2026)

Three of the six films, the school in Indonesia, the school in Moldova and the slab in Korea, can only be downloaded from their
site after a login. They were not fetched. Three films on Wikimedia Commons take their place, again chosen from still previews only:
army engineers building a road and foundations in the Philippines (2025, public domain), masons repairing the citadel of Bam in Iran
(2015, CC BY-SA 3.0) and the concreting of a bridge in the Netherlands (2018, CC BY 3.0). The barn, the site in China and the
station in Japan stay. The rules for frames, labels, numbers of people and pass marks are unchanged. All six files match the
checksums that Commons gives.

### Notes while building the fourth version

Written on 27 December 2026, before the trial is repeated with the code of this repository, before the second step is trained again and
before any new frame is labelled or scored. The changes, the rule for the limit and the pass marks above are unchanged. These notes only
say how a sentence is read where it leaves something open.

**Finder**

- **The same person in both networks.** A person of detector version 2 (its own limit of 0.38) is added if the box overlaps no box of the
  pose network by 45% or more (shared area divided by total area) and if less than three quarters of the smaller box lie inside the other.
- **Which person the points belong to.** The head of a person may be placed from the best-fitting person of the pose network (overlap at least
  40%), even if that one has a score of only 0.10 to 0.35.
- **Seen from behind** there may be no sure face point. If both shoulders have a score of at least 0.5, the head is placed above their
  middle. The text above does not say this, but the figures of 317 and 23 were reached with it, so it belongs to the design.
- **Size and height of the placed head** follow from the distance between face and shoulders and from the size of the person box. The
  numbers were fitted in the trial on films 09, 16 and 20 only, with two larger networks of the same family, and are now fixed.
- **On video** boxes from 0.10 up may continue a track but not start one, as before. A person of detector version 2 between 0.35 and its own
  limit of 0.38 counts as such a weak box.

**Second step**

- **Eight groups** are left out one at a time: films 09, 11, 12, 16, 19 and 20, Malta, and film 35. "At most 5%" is taken over all
  helmet wearers of the eight groups together whose head the new finder cut out, as in the third version.
- The new finder cuts out the heads in the number format of the test (next point).

**Test**

- **Number format of the program:** OpenVINO on the built-in graphics, because the speed mark is set for it: 16-bit numbers for both
  finders, 32-bit for the second step. Every entry is scored this way, also version 3.
- **"Always alert"** reports every person the new finder sees.
- **Frames.** The 20 more frames per film count only if the first 20 give too few cases. Then all of them count. A frame that the labeller
  marks as unusable is left out and not replaced.
- **"Enough cases" is one condition.** If any of its four numbers is not reached, marks 1 to 3 get no verdict. Marks 4 and 5 do not
  depend on it.
- **Every person counts once:** the average, over the people, of the share of their frames in which they were called. A person is a number within
  one film. If one person makes up more than 20% of the heads without a hard hat, this share decides marks 1 and 3; if one makes up more than 20% of the
  helmet wearers, it decides mark 2. Both shares are always given.
- **The 95% range** comes from 2,000 draws in two steps: six films with replacement, and in each of them stretches of 30 seconds with
  replacement. Both entries of a comparison are drawn together. This is the stricter reading. The range from drawing stretches alone
  is given next to it.
- **Calls that fit nobody** are counted as before: a person of at least 80 px who is called, overlaps no labelled person by 50% and does
  not lie in an area marked "ignore".
- **Speed.** The program normally takes five pictures per second and no more. For mark 5 this brake is taken off. A used film (Malta 1) is
  played as a camera stream in a loop, and everything runs: reading, both finders, tracking, second step, blurring and storing.

### Notes after the second step was trained

Written on 27 December 2026, while the new frames were being labelled by another AI assistant. Whoever wrote the programs had seen none of those
frames and none of the labels, and nothing of the new test had been scored. No rule and no mark was changed.

- **The trial came out exactly the same** with the code of this repository: with 32-bit numbers 317 of 413 heads and 4 of 50 helmet wearers in
  Malta, 23 of 25 and 7 of 211 on film 35. In the number format of the program it is 312 of 413 and 4 of 50, 23 of 25 and 6 of 211.
  Placing heads from the shoulders matters little: without it, 316 instead of 317.
- **The second step, trained again, has the limit 0.36** (0.20 before). With one film left out at a time it finds 301 of 413 heads in Malta, fewer than
  the old one with its limit (312), and wrongly calls 3 instead of 4 of 50 wearers there and 4 instead of 6 of 211 on film 35. So the gain
  over the third version comes from the finder. The main entry stays the new finder with the new second step, as fixed above. The file
  is locked by its SHA-256 in `results/headcheck_dev_4.json`.
- **The author's check.** The sheets show every person without a hard hat once, with the largest head. The answer counts for all heads of that
  person. A head named wrong or unclear must be corrected in the labels before anything is scored.
- **People of 70 to 79 px** are boxed by the labeller but not scored. A call about one of them does not count as a call that fits nobody.
- **Blur.** A head that was placed from body points is blurred completely, because its box is less exact. The reviewer then sees
  the person, but not whether there is a hard hat.

**Proposal, not part of the test: still objects.** A post or a machine part that is taken for a person passes the vote over 3 seconds, because it looks
the same every time. A cheap repair for a fixed camera: at every judgement keep a small grey copy of the person box (16 x 32). An alert is held back
while the box has moved by less than 2% of its height and all copies of the last 10 seconds differ by no more than the noise of the camera. People breathe, turn and
shift their weight; a post does not. The open risk is a person who really stands still. So the case should be shown as "nothing moves" instead of
being dropped. The numbers would have to be set on the used films, and the repair would need its own test on video.

### Change after development results: calls that fit nobody (27 December 2026)

Written at 23:26 on 27 December 2026, before the new test is scored and before any of the repairs below was computed. The pass marks do not change.

**Why.** Mark 4 allows 10 calls per 100 frames that fit no labelled person. With one film group left out at a time, version 4 makes 42 on the
374 used frames (11 per 100), 20 of them on the 74 Malta frames (27 per 100).

**What these calls are.** An AI assistant looked at all 42:

| | Malta | Film 35 | Films 09 to 20 | All |
|---|---|---|---|---|
| things: a jacket on a post, pigeons, reinforcement bars, a crane hook, an excavator arm | 2 | 4 | 8 | 14 |
| a second box on a person who already has one | 1 | 0 | 2 | 3 |
| real people whose label has another size, or was given to the box of a neighbour | 10 | 2 | 4 | 16 |
| real people without a label: partly hidden, visible part small | 7 | 0 | 2 | 9 |

So in Malta 17 of the 20 calls are about real people, nearly all without a hard hat. No repair can or should take these away. Only the first two rows can be repaired.

**Three repairs are tried, each with settings fixed now:**

1. **"Not a head" as a third answer.** A second logistic regression on the same 768 numbers decides "head" or "not a head", with the recipe of the second step.
   Examples of "not a head" are finder boxes from 0.10 up on the ten used films that lie on no labelled person. There are 109; 19 show a real head and
   9 are unclear, which leaves 81 (`data/not_a_head.json`). Below 0.5 for "head" the state is "unknown".
2. **Seen by the pose network alone.** If the detector has neither a person (from 0.10) nor a head there, the pose network's score must be at least 0.50 instead of
   0.35. Asking for visible face or shoulder points would not help: the network draws them on things, too.
3. **One box per person.** The rule for "already there" (45% overlap, or three quarters of the smaller box inside the other) is also used among the boxes of the
   pose network, best score first.

**When a repair is adopted.** Everything is judged on the left-out groups, the training of "not a head" included. The limit of 0.36 stays. Over all eight groups together:

- calls that fit nobody fall to at most 10 per 100 frames and by at least a quarter;
- at most 5% of the helmet wearers with a judged head are wrongly called;
- at most 3 points of the heads without a hard hat are lost, over all groups and in Malta alone.

If more than one repair meets this, they are tried together once; the combination is adopted if it meets all points with fewer calls. If none does, the program stays as it is.
Version 4 without the repair stays in the new test as one more entry for comparison.

**Result, written at 23:34 on 27 December 2026, the new test still unscored.** Calls that fit nobody on each left-out film (numbers from `results/repairs_dev_4.json`):

| Repair | 09 | 11 | 12 | 16 | 19 | 20 | 35 | Malta | All | Per 100 frames | Heads found, all (Malta) | Wearers called |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as it is | 9 | 4 | 1 | 0 | 1 | 1 | 6 | 20 | 42 | 11.2 | 360 of 479 (301 of 413) | 31 of 622 |
| "not a head" | 5 | 4 | 1 | 0 | 1 | 0 | 4 | 18 | 33 | 8.8 | 358 (300) | 29 of 611 |
| seen by the pose network alone | 7 | 4 | 1 | 0 | 1 | 0 | 5 | 20 | 38 | 10.2 | 359 (300) | 31 of 622 |
| one box per person | 9 | 3 | 0 | 0 | 0 | 1 | 6 | 18 | 37 | 9.9 | 356 (298) | 31 of 620 |

**No repair is adopted; the program stays as it is.** The best one, "not a head", takes away 9 of 42 calls (21%), where the rule asked for a quarter (11). It
costs only two heads, so it is a near miss. The quarter was this text's own reading of "clearly nearer to 10", fixed before the numbers were
known, and it is not loosened now. In Malta, where the problem is largest, the best repair leaves 18 calls (24 per 100 frames), because 17 of the 20 are
real people. So the repairs were not tried together, and there is no further entry for the test. Mark 4 may well be missed on films with many
people close together or half hidden. That would say as much about how boxes are compared with labels as about false alarms, and the report must
say which it was: the scoring program stores the place of every such call of the main entry.

### Open readings settled, always the stricter one (27 December 2026)

Written at 23:34 on 27 December 2026, before the new test is scored.

- **Mark 4: second boxes count.** A second called box on a person who already has one counts as a call that fits nobody, as the program did before.
- **Mark 4 without exceptions.** Next to the number for the mark, the number is given that would come out if people under 80 px were not boxed at all and no
  area were marked "ignore".
- **Mark 3: an empty draw counts as no lead.** When the material is drawn again and a draw contains no head without a hard hat, it counts as a lead of 0.
  Before, such draws were left out.
- **Marks 1 and 3 by the plan word by word.** The plan speaks only of face points. So both marks are also computed without heads placed from the shoulders
  and without body points of people whom the pose network scores 0.10 to 0.35. The main entry stays as it is. If a mark is met only by the main entry and not by this
  reading, the table says so in words.

### Notes after scoring the fourth version (28 December 2026)

Written at 00:26 on 28 December 2026. The test was scored once. No label, limit, model or count was changed afterwards. Its six films are used up now: they are
development material from here on and never a test again.

- **Two marks are met.** It found 64 of 78 heads without a hard hat (82%, mark 60%), against 25 (32%) for the third version: 50 points more, with a range above zero.
- **Two marks are missed.** It wrongly called 46 of 522 helmet wearers (8.8%, mark 5%), and it made 37 calls on 120 frames that fit no labelled person (31 per 100, mark 10).
- **One mark is open.** The speed over 10 minutes is not measured yet.

An AI assistant looked at every error:

- **46 wearers wrongly called.** In 38 the cut-out shows the right head and the judgement is wrong: dark or against the light 10, goggles, ear muffs, a lamp or stickers on the helmet 9,
  small or blurred 6, head bent 4, black-and-white film 2, and 7 with a clear view. In 5 the cut-out shows another place (a sleeve, a back, a neighbour), and in 3 the picture
  edge cuts the helmet off. No label is surely wrong; three dark blue helmets in a dim room cannot be told for certain.
- **The limit was too low for new places.** All 64 bare heads scored at least 0.55, while half of the 46 scored below 0.71. A limit of 0.70 would have found 62 and called 23 wearers (4.4%). That is
  hindsight, not a result. The old second step separates these films better than the new one: at 0.50 it finds 62 and calls 18. One likely reason is that 413 of the 479 bare
  heads in the training films came from one place, Malta.
- **37 calls that fit nobody:** 18 second boxes on one person, 16 of them in close-ups where a face fills the picture; 9 real people whose label has another shape; 2 arms; 8 things.
- **14 misses:** 6 of these people were in fact found and called, but with a box of another shape, so they count as missed and as a call that fits nobody. The other 8 are mostly hidden by other people or things.

## Fifth version: plan (development)

Written at 00:26 on 28 December 2026, after the errors above were looked at and before any of the changes below was computed. The five marks stay. Everything here is development on 16
used films; a fair answer needs new films.

**How everything is judged.** On all 494 used frames, in two ways. *By film:* 14 groups, as before, with Malta together and film 35 together, and each new film alone. *By place:* 8 places, with all London films left
out together. The second way is closer to a new site. The table "before" is version 4: on the ten older films with one group left out, on the six newer ones as it was scored.

**The limit.** The old rule took 5% over all used films, most of them from one place, and did not hold in new ones. Now the limit is the lowest value at which at most 5% of the helmet wearers with a judged
head are wrongly called, both by film and by place.

**Changes:**

1. **Second step, three ways of training, each with its own limit:**
   (a) the recipe as it is, with the heads of the six films added;
   (b) the same, but every place has the same weight within each class, and no head counts more than three times the usual film weight;
   (c) the recipe of (a) with five copies of a head instead of three: one darkened to 25 to 60% (half of them also grey), and one shrunk to a head of 12 to 25 px.
   The one that finds most heads by place is taken. It must call fewer than 46 wearers on the six newer films and lose at most 3 points of the heads over all films.
2. **One call per person.** If the head boxes of two people overlap by 25% or more, they are one person, and the box with the higher score stays.
3. **Too close to judge.** A head taller than 15% of the picture height (162 px of 1080) is not judged, and the page says so. The number comes from geometry: with a vertical field of view of 45 degrees a head of
   25 cm fills 15% at 2 metres. A fixed site camera hangs higher and farther away than that. This changes what the program is for, so it is judged on heads up to that size; what is lost over all heads is given as well
   (28 of the 78 heads without a hard hat in the last test are taller).
4. **More people.** The limit of the pose network goes from 0.35 to 0.25.
5. **"Not a head".** The third answer tried before, trained again with places from the six newer films that an AI assistant looked at.

**What is adopted.** Changes 2 to 5 are tried one by one on top of the chosen second step. All conditions must hold by film and by place:

- 2, 3 and 5: calls that fit nobody fall by at least 10%, no more wearers are called, and at most 1 point of the heads without a hard hat is lost (change 3: among heads up to 162 px);
- 4: at least 1 point more heads are found, with less than 1 additional call per 100 frames that fits nobody, and at most 5% of the wearers called.

What is adopted is then put together, and the limit is chosen once more by the same rule. If the whole is worse than version 4 in any mark by place, that is said.

### First result of the fifth version, and a rule that was wrong

Written at 00:37 on 28 December 2026, after change 1 was computed and before changes 2 to 5 were.

**By the rule above no second step may be taken.** Judged by place, the three ways of training find 381, 381 and 374 of 557 heads without a hard hat at their own limits (0.65, 0.63 and 0.69). Version 4 finds 429 at its
limit of 0.36. They lose 9 to 10 points, and the rule allowed 3.

**The rule compared with the wrong thing.** At 0.36 version 4 breaks mark 2 by far as soon as a whole place is left out: it calls 268 of 960 helmet wearers (28%), most of them in London, where only the
film-by-film check had looked good (31 of 622). Any limit that keeps mark 2 has to cost heads. This was seen only after the numbers were there.

**Amendment, made after seeing the numbers of change 1.** The second steps are compared at the same standard: each at the limit that the new rule for the limit gives it. Version 4's recipe then needs a limit of
0.96 and finds 322 heads by place, against 381, 381 and 374. The best one is taken if it finds more than that and calls fewer than 46 wearers on the six newer films. The rest of the plan, changes 2 to 5 with their
rules, stays as written. Because of this amendment the choice of the second step is weaker evidence than the plan intended. Only new films can confirm it.

### Fifth version: development results (28 December 2026)

Written at 00:49 on 28 December 2026. **Development, not a test.** All numbers come from `results/fifth_dev.json`.

- **Second step: (a).** (a) and (b) find the same number of heads by place, so the simpler one is taken. Its limit is 0.65. More training heads do not separate hard hats from other heads any better: ordered by score, version 4's classifier does as
  well on the six newer films as the new ones. What helps is the limit, which now has to hold for a place nobody has seen.
- **One call per person, too close, and "not a head" are adopted.** Each takes away 15 to 30% of the calls that fit nobody and costs less than 1 point of the heads in its count.
- **More people is not adopted.** A lower limit of the pose network finds 10 more heads and makes 9 more calls that fit nobody (by place). That is 1.8 per 100 frames; the rule allowed less than 1. Of the 14 people missed in the last test it would
  bring back 3. Six others were found, only with another box, and most of the rest are hidden. No cheap step helps there.

Each cell gives heads without a hard hat found / helmet wearers wrongly called / calls that fit nobody. Everything from the place of the film was left out of the training; all London films are one place.

| Film (frames) | Heads without / helmet wearers | Fourth version | New second step | One call per person | Too close to judge | More people (0.25) | "Not a head" | **Fifth version** | Fifth, without heads that are too close |
|---|---|---|---|---|---|---|---|---|---|
| London 09 (31) | 22 / 63 | 22 / 29 / 18 | 21 / 10 / 9 | 21 / 10 / 9 | 20 / 10 / 9 | 21 / 10 / 9 | 21 / 10 / 7 | 20 / 10 / 7 | 20 / 10 / 7 |
| London 11 (33) | 8 / 73 | 7 / 20 / 8 | 7 / 2 / 3 | 7 / 2 / 2 | 7 / 2 / 3 | 7 / 2 / 3 | 7 / 2 / 3 | 7 / 2 / 2 | 7 / 2 / 2 |
| London 12 (35) | 2 / 46 | 2 / 12 / 3 | 2 / 0 / 1 | 2 / 0 / 0 | 2 / 0 / 1 | 2 / 0 / 1 | 2 / 0 / 1 | 2 / 0 / 0 | 1 / 0 / 0 |
| London 16 (29) | 8 / 53 | 7 / 26 / 0 | 6 / 5 / 0 | 6 / 5 / 0 | 5 / 4 / 0 | 6 / 5 / 0 | 6 / 5 / 0 | 5 / 4 / 0 | 5 / 4 / 0 |
| London 19 (32) | 1 / 74 | 1 / 31 / 6 | 1 / 5 / 1 | 1 / 5 / 1 | 1 / 5 / 1 | 1 / 5 / 1 | 1 / 5 / 1 | 1 / 5 / 1 | 1 / 5 / 1 |
| London 20 (40) | 0 / 124 | 0 / 65 / 1 | 0 / 6 / 0 | 0 / 6 / 0 | 0 / 6 / 0 | 0 / 6 / 0 | 0 / 6 / 0 | 0 / 6 / 0 | 0 / 6 / 0 |
| London 35, both parts (100) | 25 / 211 | 25 / 36 / 12 | 23 / 2 / 4 | 23 / 2 / 4 | 21 / 2 / 4 | 23 / 2 / 6 | 23 / 2 / 4 | 21 / 2 / 4 | 21 / 2 / 4 |
| Malta, both films (74) | 413 / 50 | 301 / 3 / 20 | 262 / 1 / 19 | 259 / 1 / 17 | 262 / 1 / 19 | 269 / 1 / 22 | 262 / 1 / 17 | 259 / 1 / 15 | 259 / 1 / 15 |
| Barn, Germany (20) | 26 / 0 | 21 / 0 / 3 | 18 / 0 / 3 | 18 / 0 / 2 | 15 / 0 / 2 | 20 / 0 / 3 | 17 / 0 / 3 | 14 / 0 / 2 | 13 / 0 / 2 |
| Building site, China (20) | 7 / 47 | 7 / 10 / 3 | 6 / 3 / 3 | 6 / 3 / 2 | 3 / 3 / 1 | 6 / 4 / 4 | 6 / 3 / 3 | 3 / 3 / 1 | 3 / 3 / 1 |
| Station, Japan (20) | 0 / 400 | 0 / 22 / 8 | 0 / 5 / 5 | 0 / 4 / 4 | 0 / 5 / 5 | 0 / 6 / 4 | 0 / 5 / 3 | 0 / 4 / 2 | 0 / 4 / 2 |
| Army engineers, Philippines (20) | 9 / 35 | 8 / 2 / 4 | 8 / 2 / 3 | 8 / 2 / 2 | 2 / 2 / 0 | 8 / 2 / 3 | 8 / 2 / 3 | 2 / 2 / 0 | 2 / 2 / 0 |
| Citadel of Bam, Iran (20) | 31 / 5 | 25 / 3 / 16 | 24 / 1 / 14 | 23 / 1 / 6 | 12 / 1 / 2 | 25 / 1 / 17 | 24 / 1 / 11 | 12 / 1 / 0 | 12 / 1 / 0 |
| Bridge, Netherlands (20) | 5 / 35 | 3 / 9 / 3 | 3 / 4 / 3 | 3 / 4 / 3 | 1 / 4 / 3 | 3 / 4 / 4 | 2 / 4 / 2 | 1 / 4 / 2 | 1 / 4 / 2 |
| **all** | 557 / 1216 | 429 / 268 / 105 | 381 / 46 / 68 | 377 / 45 / 52 | 351 / 45 / 50 | 391 / 48 / 77 | 379 / 46 / 58 | 347 / 44 / 36 | 345 / 44 / 36 |

**The fifth version** is version 4 with the second step (a), the limit 0.65 and the three adopted changes. It is switched on with `--headcheck models/headcheck_5.json`. The normal setting stays version 4, because only that one has been tested.
On the six newer films it calls 14 of 522 helmet wearers instead of 46, and makes 7 calls that fit nobody instead of 37. It finds 31 of 48 heads (65%) that are not too close; version 3 finds 18 of these. Counted over all 78 heads it finds
32 (41%), because 30 of them are too close to be judged. (The plan above said 28; it had counted by height alone, and a wide head counts as well.)

**What to expect on new films.** The six newer films have shaped the changes, so they flatter them. The places differ a lot. With the limit chosen on the other places, the share of wearers wrongly called runs from 1% (Japan) and 5% (London) to 11%
(China, Philippines) and 18% (Netherlands), the last three from few people. Counted per wearer that is 4%, counted per place about 7%. So mark 2 is more likely missed than met; perhaps one chance in four. For heads found 60 to 80% is likely, and for calls that fit
nobody 2 to 13 per 100 frames, both more likely met than not.

**What a fair test needs.** Places count more than frames: 400 of the 522 wearers in the last test came from one film. A rough calculation with the spread between the places above gives:

- at least 12 films from 12 new places, 20 frames each, seen from above or from some distance as a fixed camera would;
- at least 600 helmet wearers, about 50 per film and no more than 100 from one, and at least 100 heads without a hard hat, about 8 per film.

If the true rate of wrong calls is 3%, such a test passes mark 2 in about 9 of 10 cases; if it is 7%, in about 1 of 10. With six films the two could hardly be told apart. Before the frames are drawn it must be written down that heads taller than 15% of the picture
are left out of the count, like people under 80 px. It should also be decided then whether a call fits a person by the body box, as now, or by the place of the head. In the last test 6 people counted as missed and as a call that fits nobody
at the same time, only because their box had another shape.

### One more round on the second step: plan (28 December 2026)

Written at 01:08 on 28 December 2026, before anything below was computed. Development material only, the same 16 films. The five marks stay. The rest of the fifth version (finder, one call per person, too close, "not a head") stays as it is.

**Three ideas, each alone first:**

- **A. Changed cut-outs.** Four more copies of every training head, on top of the three. Each is moved, half of them mirrored, and then changed at random: turned by up to 25 degrees (half of the copies); one change of light in 80% of them, with equal
  chance dark (25 to 70%), bright (120 to 180%), low contrast (30 to 70% of it), or against the light (head to 20 to 50%, surroundings to 120 to 160%); grey in 25%; in half of them either shrunk to a head of 12 to 30 px or blurred (1 to 4 px of 224);
  JPEG quality 15 to 50 in half of them. Goggles, ear muffs and stickers cannot be made this way.
- **B. A larger picture network.** DINOv2-base (Meta, Apache-2.0, 346 MB, SHA-256 of the official file checked) instead of DINOv2-small, with the three plain copies. It also gives the numbers for "not a head", so that only one network runs.
- **C. The average** of two second steps: the new one and one trained by the recipe of the third version (films 09, 11, 12, 16, 19, 20 and the public pictures). The mean of the two scores counts.

**How they are compared.** Every place is judged by classifiers that have seen nothing from it. For each left-out place the limit is chosen on the other places only, and so that there as many heads without a hard hat are found as the fifth version
finds with its own limit. Then the left-out place is counted. So all variants find about the same number of heads, and what differs is the wrong calls on helmet wearers. Heads that are too close are left out of the count.
Reported are the sum, every place, the mean over the places with at least 15 wearers, and the worst of these.

**When an idea helps.** All of these must hold: at least one sixth fewer wearers wrongly called in sum than the fifth version; the mean over the places not higher; the worst place not higher; at most 1 point fewer heads found; and
the whole program stays at 5 pictures per second or more.

**Second round.** If two or three ideas help alone, they are also tried together, in pairs and all three. A combination must meet the same conditions and call fewer wearers than its best part. At most one variant is taken: the one with the fewest wrong calls in
sum; if two differ by no more than 2 calls, the one with the lower mean over the places; if that is equal, the simpler one. If nothing helps, the fifth version stays as it is. The limit is then set by the rule of the fifth version: at most 5% by film and by place.

This is the third choice made on the same films. Each one makes the numbers look a little better than they are.

**The aim of the limit, changed.** Written at 01:45 on 28 December 2026, while the larger network was still being computed. Known at this point: A and C as described above, each at an aim of 5%, and a forecast for version 5 with that aim (about
6% of the wearers called and 79% of the heads found, as a mean over the places). Not known: what any other aim gives. A limit that aims at exactly 5% in development has at best an even chance to stay under 5% in new places. Heads found have more room above their mark. So
the final limit aims at half of the mark: at most 2.5% of the wearers with a judged head, by film and by place. If fewer than 65% of the heads without a hard hat are then found by place, in sum or as a mean over the places, the aim stays at 5%. The comparison of
A, B and C is not touched by this.

### The round on the second step: results

Written at 02:29 on 28 December 2026. Development, not a test. Each cell: helmet wearers wrongly called / heads without a hard hat found / calls that fit nobody. The limit of every variant was chosen on the other places so that as many heads are
found there as the fifth version finds. The finder and the four other rules are the same everywhere (`results/fifth_round_2.json`).

| Place left out | Fifth version | A. changed cut-outs | B. larger network | C. average |
|---|---|---|---|---|
| London, 7 films | 31 of 638 / 56 of 60 / 15 | 23 of 638 / 54 of 60 / 13 | 14 of 638 / 46 of 60 / 10 | 36 of 638 / 55 of 60 / 19 |
| Malta | 1 of 50 / 257 of 413 / 15 | 2 of 50 / 287 of 413 / 16 | 2 of 50 / 281 of 413 / 17 | 1 of 50 / 249 of 413 / 14 |
| Barn, Germany | 0 of 0 / 13 of 20 / 2 | 0 of 0 / 13 of 20 / 2 | 0 of 0 / 16 of 20 / 2 | 0 of 0 / 14 of 20 / 2 |
| Building site, China | 4 of 35 / 3 of 4 / 1 | 3 of 35 / 3 of 4 / 1 | 1 of 35 / 1 of 4 / 0 | 3 of 35 / 3 of 4 / 1 |
| Station, Japan | 3 of 400 / 0 of 0 / 2 | 6 of 400 / 0 of 0 / 2 | 7 of 400 / 0 of 0 / 3 | 2 of 400 / 0 of 0 / 2 |
| Philippines | 2 of 19 / 2 of 3 / 0 | 2 of 19 / 2 of 3 / 0 | 3 of 19 / 2 of 3 / 0 | 1 of 19 / 2 of 3 / 0 |
| Bam, Iran | 1 of 5 / 12 of 18 / 0 | 0 of 5 / 12 of 18 / 0 | 1 of 5 / 12 of 18 / 1 | 0 of 5 / 12 of 18 / 0 |
| Netherlands | 5 of 34 / 1 of 3 / 2 | 4 of 34 / 1 of 3 / 2 | 3 of 34 / 1 of 3 / 1 | 4 of 34 / 1 of 3 / 2 |
| **sum** | 47 of 1181 / 344 of 521 / 37 | 40 of 1181 / 372 of 521 / 36 | 31 of 1181 / 359 of 521 / 34 | 47 of 1181 / 336 of 521 / 40 |
| mean share of wearers called per place | 7.4% | 6.7% | 5.9% | 5.6% |
| worst place | Netherlands 15% | Netherlands 12% | Philippines 16% | Netherlands 12% |

- **By the rule nothing is taken.** *A* calls 40 wearers; one sixth fewer than 47 would have been 39. *B* calls 31, a third fewer, but its worst place is worse (3 of 19 wearers in the Philippines against 5 of 34 in the Netherlands), and it finds 10 fewer heads in London.
  *C* calls as many as before and finds 8 fewer heads; only its mean over the places is lower. So there was no second round either.
- **Both A and B are near misses, and that is said openly.** One rule of this version had already been changed after its numbers were seen. It is not done again. A costs nothing at run time and is no worse in the sum, the mean and the worst place. So it goes into the test as one more entry *for
  information*. Whatever it reaches there does not count for the marks of version 5.
- **B would also cost speed.** On this laptop, with other programs running, one head took 117 ms with the larger network and 56 ms with the small one, on the built-in graphics. Whether the whole program would stay at 5 pictures per second was not measured, because B failed before that.
- **The aim of the limit stays at 5%.** With an aim of 2.5% the limit would be 0.83 and only 61% of the heads would be found by place; the condition was 65%. So the limit stays at 0.65.

So the fifth version goes into its test unchanged.

## Test of the fifth version: plan

*Replaced on 28 December 2026, 06:16, by "Test of the fifth version: the plan that counts" at the end of this file. Kept as a record.*

Written at 02:29 on 28 December 2026, before any film for it was looked for or fetched.

**What is tested.** Version 5 as it is now: the finder of version 4, one call per person, "too close to judge", "not a head", second step (a), limit 0.65. The file `models/headcheck_5.json` is locked by its SHA-256 in `results/version_5.json`. Beside it on the same frames: versions 3 and 4 as published, "never alert",
"always alert", and for information version 5 with changed cut-outs (A, limit 0.64). From now on nothing of these is changed.

**Films.** At least 12 films from 12 different places, none of them London, Malta or a place of the fourth test. They are chosen from still pictures only; no model runs on them before the scoring. Free licence, to be fetched without a login, checksum noted. Building or civil works,
seen as a fixed site camera would see them: from above or from some distance. Films that are mostly interviews or close-ups are not taken. By the stills at least 8 films should show people with hard hats and at least 6 people without. A film that does not give 20 usable frames is replaced by the
next candidate, and the list of candidates with every reason is kept.

**Frames.** 20 per film, evenly spaced, at least 3 seconds apart, and up to 20 reserves halfway between them. No detector helps. A second is refused if it shows a title or a fade, nobody of 80 px or more, a child who can be recognised, or **a head taller than 15% of the picture** (162 px of 1080; the sheets
for choosing carry a mark of that length). The program is for fixed cameras, so such pictures are kept out from the start, and nothing has to be left out of the count later. The next later second that is not refused is taken. If the labeller still finds such a head, or a frame is unusable for another reason, the next
reserve of the same film takes its place.

**Labels** as in the fourth test: drafted by an AI assistant, checked by a second AI pass, neither having seen any output of a model; a number for every person; the author looks at a sheet with every person without a hard hat; all of it committed before the scoring.

**Which helmet wearers count.** At most 100 per film. If a film has more, all its wearers are put into an order drawn with the seed 20261231, from the labels alone, and the first 100 count.

**Whom a call fits.** A call fits a labelled person if the head it judged has its centre inside that person's head box, or if the two body boxes overlap by at least half. A helmet label holds only the shell, so its box is first extended down to the chin. Heads are matched first, bodies second. Each labelled person takes one
box, the one with the best score. Every further call about the same person counts as a call that fits nobody. This is new: in the fourth test only the body counted, and 6 people were counted as missed and as a false call at once. It holds for all versions.

**The same five marks,** for version 5:

1. at least 60% of the heads without a hard hat found;
2. at most 5% of the helmet wearers wrongly called;
3. at least 10 points more found than version 3 on the same frames, with a 95% range above zero (drawn again by film and stretch of time; a draw without any such head counts as no lead);
4. at most 10 calls per 100 frames that fit no labelled person;
5. at least 5 pictures per second for the whole program over 10 minutes on the laptop (Iris Xe), with nothing else running.

**Enough cases.** The aim is about 100 heads without a hard hat and about 600 counted helmet wearers. Marks 1 to 3 get a verdict only with at least 60 heads without from 30 people in 6 films, and 300 counted wearers from 75 people in 8 films. If the first 20 frames per film give fewer, all usable reserves join. If that is still not
enough, counts are given and no percentages. If one person makes up more than 20% of the cases, the share in which every person counts once decides, as before.

**Also given:** every film on its own; the mean over the films, in which every film counts the same; the number for mark 4 without the exceptions for small people and "ignore" areas; the place of every call that fits nobody; and the photos of cloth head coverings, repeated as a check.

**What is expected.** From the used films under this way of counting, with every place judged by classifiers and a limit that have not seen it:

| Mark | Expected | Chance to meet it, roughly |
|---|---|---|
| 1, heads found | 65 to 90% | 9 in 10 |
| 2, wearers wrongly called | 3 to 9%, middle 6% | 3 in 10 |
| 3, lead over version 3 | 5 points (Malta) to 40 points (Bam) | 6 in 10 |
| 4, calls that fit nobody | 0 to 7 per 100 frames | 9 in 10 |
| 5, speed | 8.3 pictures per second for version 4 and 8.4 for version 5, one minute each on a fully busy computer | 9 in 10 |

All five together: about 1 in 6. These chances come from few places and from films that shaped the version, so they are more likely too high than too low.

**Afterwards.** The test is scored once, by `python -m tools.eval_fifth`. No label, limit or model is changed after that. A missed mark is reported as missed. The films then become development material.

## Fifth version: several frames per person, and how much more training material would help

Written at 03:11 on 28 December 2026, before anything below was computed. No film for the test has been fetched. Development on the same 16 used films. **This is the fourth choice made on these films.** Each one makes the numbers look better than they are.

**Why.** The running program never reports a person after one look. It judges the same person once per second and needs at least 3 judgements, more than half of them "no hard hat". The tests so far count one single frame. So they measure something harder than what the program does. Several
looks can take away errors that change from second to second: blur, small size, a bent head. Errors that stay, such as light from behind or goggles on the helmet, are likely to stay.

**Idea D: three looks at one person.**

- **Pictures.** 11 pictures at 5 per second, from 1.0 second before the labelled frame to 1.0 second after it: 2 seconds in all. They are scaled and padded like the labelled frame.
- **Cuts.** If the small grey copies (96 x 54) of two neighbouring pictures differ by more than 20 grey levels on average, there is a cut or a quick fade between them. Everything on the far side of it is dropped.
- **People.** Who is found is decided on the labelled frame alone, exactly as in version 5. The finder and the tracker of the program then run over the pictures in their order. A person belongs to the track whose box overlaps theirs most in the labelled frame, by at least a half.
- **Judgements.** One on the labelled frame. One before and one after it: on the picture farthest away among those at 1.0, 0.8 and 0.6 seconds in which the track has a head that may be judged. "Not a head" is no judgement.
- **Decision,** as in the program: "no hard hat" if more than half of the judgements say so. With three judgements two are enough, with two both must agree, with one it decides alone. How many people have three, two, one or none is reported.
- A person whose head cannot be judged on the labelled frame is judged by the other looks, as the program would do it.

**What is compared,** every place left out: version 5; version 5 + D; A + D; B + D; A + B + D. A is the training with changed cut-outs, B the larger network. Nothing else is tried. The limits are chosen as in the last round: on the other places, so that as many heads are found there as version 5 finds.

**The rule** is the one of the last round, unchanged. A variant qualifies if it calls at least one sixth fewer helmet wearers in sum than version 5; if its mean over the places with at least 15 wearers is not higher; if its worst place is not higher; if it finds at most 1 point fewer heads; and, for the variants with B, if the
whole program reaches 5 pictures per second in a one-minute trial on Malta 1, also when the computer is busy. The variant with the fewest wrong calls in sum is taken; if two differ by no more than 2 calls, the one with the lower mean over the places; if that is equal, the simpler one (in the order named above). If none qualifies, version 5
stays. The final limit follows the rule of version 5: at most 5% by film and by place.

**If D is adopted, the test must not become easier without anybody noticing.** The labels stay on the middle frame. The marks and their numbers do not change. All versions are then judged both ways, and the table shows the result from the single frame next to the result from three looks, for every mark. The marks are held against the three looks, and
mark 3 compares three looks with three looks. This is written here before it is known whether D helps.

**Learning curve.** The question is whether pictures from more places would still help. The recipe of version 5 is trained again with fewer places: for every left-out place on 0, 2, 4, 6 and all 7 of the other places; for 2, 4 and 6 with six random choices each (seed 20261230). The public pictures are always in. One single frame per person, limits as above. Reported are the wrong calls on
wearers in sum and as a mean over the places, and the share of pairs (one bare head, one helmet) that the scores put in the right order. **The curve counts as still falling** if the wrong calls in sum with all 7 places are at least 10% below the average with 4 places.

### Three looks and the learning curve: results

Written at 05:05 on 28 December 2026. Development, not a test; the fourth choice on the same films. Each cell: helmet wearers wrongly called / heads without a hard hat found / calls that fit nobody. Limits chosen on the other places at equal numbers of heads
(`results/fifth_round_3.json`).

| Place left out (wearers / heads) | Version 5, single frame | Version 5 + D | A + D | B + D | A + B, single frame | A + B + D |
|---|---|---|---|---|---|---|
| London, 7 films (638 / 60) | 31 / 56 / 15 | 23 / 54 / 17 | 19 / 53 / 17 | 6 / 45 / 12 | 10 / 47 / 6 | 6 / 50 / 11 |
| Malta (50 / 413) | 1 / 257 / 15 | 1 / 262 / 19 | 1 / 264 / 18 | 2 / 275 / 20 | 2 / 272 / 17 | 1 / 270 / 18 |
| Barn, Germany (0 / 20) | 0 / 13 / 2 | 0 / 14 / 2 | 0 / 14 / 2 | 0 / 15 / 2 | 0 / 16 / 2 | 0 / 15 / 2 |
| Building site, China (35 / 4) | 4 / 3 / 1 | 4 / 3 / 0 | 2 / 3 / 0 | 1 / 2 / 0 | 2 / 2 / 0 | 1 / 3 / 0 |
| Station, Japan (400 / 0) | 3 / 0 / 2 | 4 / 0 / 2 | 5 / 0 / 2 | 6 / 0 / 3 | 5 / 0 / 3 | 4 / 0 / 3 |
| Philippines (19 / 3) | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 | 0 / 2 / 0 | 1 / 2 / 0 |
| Bam, Iran (5 / 18) | 1 / 12 / 0 | 1 / 12 / 0 | 0 / 12 / 0 | 1 / 12 / 1 | 1 / 13 / 1 | 1 / 12 / 1 |
| Netherlands (34 / 3) | 5 / 1 / 2 | 4 / 1 / 2 | 2 / 1 / 2 | 3 / 1 / 1 | 2 / 1 / 1 | 2 / 1 / 1 |
| **sum** (1181 / 521) | 47 / 344 / 37 | 39 / 348 / 42 | 31 / 349 / 41 | 21 / 352 / 39 | 22 / 353 / 30 | 16 / 353 / 36 |
| mean share of wearers called per place | 7.4% | 6.7% | 4.7% | 4.8% | 3.1% | 3.0% |
| worst place | Netherlands 15% | Netherlands 12% | Philippines 11% | Philippines 11% | Netherlands 6% | Netherlands 6% |

- **All four variants with three looks meet the rule. A + B + D has the fewest wrong calls and is taken,** because the speed condition is met as well: 8.5 pictures per second for one minute on Malta 1, with the processor 30% busy before. A trial on a fully
  busy computer was not possible in a fair way (this program had to give way to others). To save time both networks of the finder now share one prepared picture; that changes no result.
- **Three looks help, but less than the training.** Alone they take the wrong calls from 47 to 39: 14 disappear and 6 new ones appear. What disappears is mostly not what was expected. Of 11 dark helmets in the shade or against the light 6 disappear, of 9 small or blurred heads only 1, of 7 bent heads 2, of 8 half-hidden heads 2, and
  neither of the 2 with goggles or ear muffs. Within one second small and blurred heads stay small and blurred. Those errors go away through A and B: together with D they leave, of these 47, 1 small or blurred, 3 dark, no bent and 1 with ear muffs, 8 in all; the other 8 of the 16 are new.
- **How many looks there were.** Of the found helmet wearers 562 were judged three times, 150 twice, 216 once and 37 never. In 111 of the 494 clips a cut took pictures away; these films are edited, a fixed camera is not.
- **The other side of it:** three looks make a few more calls that fit nobody (36 instead of 30). A likely reason: a box whose head cannot be judged in the labelled frame is now judged by the pictures beside it.

**The final limit.** Two sentences written before disagree. The text of this round says "at most 5% by film and by place"; the last rule for the final limit, written at 01:45, aims at half of the mark, 2.5%, if at least 65% of the heads are still found by place. The stricter one is used. With it the limit is 0.59: by place
23 of 928 judged wearers are called and 361 of 521 heads found (69%); from the single frame 36 and 364. With an aim of 5% it would be 0.4, with 46 wearers called and 383 heads found. This was decided after both numbers were known.

**The learning curve does not support asking for more films** (`results/learning_curve.json`; version 5's recipe, one single frame per person):

| Other places used for training | Labelled film heads, average | Wearers wrongly called (lowest to highest) | Mean per place | Heads found | Pairs in the right order |
|---|---|---|---|---|---|
| 0 | 0 | 35 (35 to 35) | 4.9% | 365 | 98.5% |
| 2 | 372 | 40 (22 to 56) | 6.3% | 359 | 98.1% |
| 4 | 889 | 57 (31 to 89) | 7.0% | 352 | 97.9% |
| 6 | 1285 | 58 (38 to 86) | 7.6% | 340 | 97.7% |
| 7 | 1551 | 47 (47 to 47) | 7.4% | 344 | 97.0% |

- By the criterion written down before, the curve "is still falling": 47 with all places is more than 10% below 57 with four. **That criterion was a bad one.** Seen as a whole the curve does not fall. With no film at all, only the public pictures, there are 35 wrong calls and more heads found than with all seven places. The choice of the
  places moves the result far more (31 to 89 with four places) than their number.
- The likely reason: the heads of one film are a few people, seen many times under the same light, and each counts three times. The roughly 1,600 public pictures come from very many places. Variety counts, not the number of heads.
- So more frames from more films of the same kind would probably not lower the wrong calls. If new pictures are collected at all, then single photos from many different places: hard hats in the shade and against the light, with goggles, ear muffs, headlamps and face masks. How many are needed cannot be read off this curve.
- **A lead that was not followed,** because this round allowed nothing else: training without the film heads, or with less weight for them. It would be the fifth choice on the same films.

### Changes to the plan of the test

*Replaced on 28 December 2026, 06:16, by "Test of the fifth version: the plan that counts" below. Kept as a record.*

Written at 05:05 on 28 December 2026, before any film was looked for or fetched. They replace the sentences they name; everything else in the plan stays.

- **What is tested.** Version 5 is now: the finder of version 4, one call per person, "too close to judge", "not a head", the second step A + B (`models/headcheck_5.json`, DINOv2-base, trained with changed cut-outs, limit 0.59), and **three looks at a person**. For information the best candidate without the larger network
  is scored too: A + D (`models/headcheck_5a.json`, DINOv2-small, limit 0.58). All files are locked by their SHA-256 in `results/version_5.json`.
- **The labels stay on the middle frame, and the test shows both ways.** Versions 3, 4 and 5 are each judged by three looks and from the single labelled frame. The marks are held against the three looks, because that is what the program does; mark 3 compares three looks with three looks. The result from the single frame stands next to
  it for every mark. The numbers of the five marks do not change. Compared with the fourth test this makes marks 1 to 4 easier, and every report of the result has to say so.
- **Frames.** The sentence "No detector helps" no longer holds. Nobody looks at the pictures while they are drawn. A program (`tools/draw_frames_5.py`) passes over fades, seconds less than 3 seconds from another frame, seconds less than 2 seconds from an end of the film, and frames in which the finder of version 5 places a head taller
  than 15% of the picture. Nothing else the finder sees is stored or shown. This has a price: a frame in which the finder wrongly places such a head on a thing drops out, too. How often a second was passed over for this reason is reported per film.
- **Titles, frames without people and children** are no longer sorted out while drawing. The labeller marks them as unusable, and the next reserve of the film takes their place. "Without people" is decided by the labeller, never by the finder, because otherwise the people it misses would disappear from the test.
- **Pictures around each frame.** For every frame and every reserve the ten pictures at 0.2, 0.4, 0.6, 0.8 and 1.0 seconds before and after it are stored and listed with their SHA-256: 40 x 11 pictures per film, for 12 films about 5,000 pictures or 3 to 4 GB. The labeller does not need them.
- **Speed.** Mark 5 is measured with the network that version 5 really uses.

**What is expected now.** From the used films under the counting rule of the test, every place judged without having been seen:

| Mark | Expected | Chance to meet it, roughly |
|---|---|---|
| 1, heads found | 65 to 90%, middle 80% | 9 in 10 |
| 2, wearers wrongly called, three looks | 1.5 to 4% on paper; with the slip of the fourth test (5.0% in development, 8.8% in the test) 3 to 7% | 6 in 10 |
| the same from the single frame, for information | 3 to 5.5% on paper | 4 in 10 |
| 3, lead over version 3 | 10 points (Malta) to 50 points (Bam) | 7 in 10 |
| 4, calls that fit nobody | 1 to 9 per 100 frames | 8 in 10 |
| 5, speed | 8.5 per second for one minute | 8 in 10 |

All five together: about 1 in 4. **These chances are more likely too high than too low.** They come from eight places, two of which hold most of the heads, and the version was chosen four times on these same films.

## Test of the fifth version: the plan that counts

Written at 06:16 on 28 December 2026, after an independent check of the plan and before any film was fetched. No film has been downloaded; an AI assistant chose the films from small still pictures. **This text replaces "Test of the fifth version: plan" and "Changes to the plan of the test".** Both stay above as a record. Where they
say something else, this text counts. The model files, the limit 0.59, the three looks and the five marks are unchanged.

### What is tested

- **Version 5:** the finder of version 4, one call per person, "too close to judge", "not a head", the second step `models/headcheck_5.json` (DINOv2-base, changed cut-outs, limit 0.59), three looks at a person.
- **Beside it on the same frames:** versions 3 and 4 as published, "never alert", "always alert", and for information the candidate with the smaller network (`models/headcheck_5a.json`, limit 0.58). Each version is judged by three looks and from the single labelled frame.
- All files are locked by their SHA-256 in `results/version_5.json`.
- **Speed decides which network version 5 has, and that is still open.** The larger network was chosen on a one-minute trial. The condition asked for a trial on a busy computer, and that was not possible. So the condition counts as met only when the whole program has run for ten minutes at 5 pictures per second or more
  (`python -m tools.bench_program --version 5`). This run comes before the scoring, and the scoring program refuses without it. If it stays below 5, version 5 has the smaller network, and the ten minutes are run again with that one.

### Films

- At least 12 films from 12 different places, none of them London, Malta or a place of the fourth test. Free licence, no login, checksum noted. The full list with every reason is kept.
- A film of which no frame can be used does not count as one of the 12.
- They are chosen from still pictures by an AI assistant. No detector and no classifier is run for the choice.
- **What a model does before the scoring:** while the frames are drawn, the finder of version 5 looks for heads that are too tall (see below). It says yes or no for one second at a time. Nothing else of its output is shown or stored. No second step and no version is run on the films before the scoring.

### Frames

- **20 per film, evenly spaced, at least 3 seconds apart, at least 2 seconds from both ends of the film,** and up to 20 reserves halfway between them. For 20 frames a film must be at least 61 seconds long.
- **Short films** give as many frames as fit at this distance: the first possible second is 2, the last is 2 seconds before the end, so a film of 31 seconds gives 10. They are taken from the start of the film: a frame at the first usable second, the next one at the first usable second that is at least 3 seconds later, and
  so on. No closer spacing. Such a film has no reserves. (A film needs two minutes for all its reserves, because they too keep 3 seconds from every frame. Under two minutes it has few or none.) The same is done if a longer film does not give 20 frames in the usual way because of fades or tall heads.
- **A program draws, nobody looks.** `tools/draw_frames_5.py` passes over a second for one of these reasons only: a fade; less than 3 seconds from another frame; less than 2 seconds from an end; the finder places a head taller than 15% of the picture; there is no picture at that second. How often each reason came up is reported per
  film.
- **Pictures around a frame.** For each frame the ten pictures at 0.2, 0.4, 0.6, 0.8 and 1.0 seconds before and after it are stored. Each gets its place from its own time in the film, not by counting. The picture in the middle must be the labelled frame (at most 6 grey levels apart on average).
  **Gaps:** if the film has no picture for a place, the place stays empty and is listed. Everything on the far side of the gap is not used, as with a cut. The person then has two looks or one, and the result says how many people had how many. If the middle picture is missing or is another one, the second is passed over.

### Labels

- The rules are in one file, [labelling_rules_5.md](labelling_rules_5.md). It is complete; whoever labels needs nothing else. It differs from the rules of the earlier tests in some points and counts for this test.
- **A picture without a person of 80 px or more is unusable** in this test, as are titles, blended pictures, children who can be recognised, and a head taller than 15% of the picture. The rules of the earlier tests called a picture without people usable. The labeller decides this from the picture, not from the finder: every person
  is boxed, also one that a program might miss. It follows that the test says nothing about false calls on an empty site.
- An unusable frame is replaced by the next reserve of its film, as long as there is one.
- **A label counts only when it is marked as finished.** Without the mark the program treats the frame as not labelled and does not score. An unusable frame needs its reason. A finished label without any person of 80 px is refused.
- **Films that lose frames are named.** For every film the check and the result show how many frames were planned, how many are usable, and why the others are not. A film is not left out for having few.
- As before: drafted by an AI assistant, checked by a second AI pass, neither having seen any output of a model; every person has a number; the author looks at a sheet with every person without a hard hat; all of it is committed before the scoring.

### Counting

- **Whom a call fits.** First by the head: the head that was judged has its centre inside the labelled head (a helmet box is first extended down to the chin). Then by the body: overlap of at least a half. Each labelled person takes one call, the one with the best score. Every further call fits nobody. The rule holds for all versions.
- **At most 100 helmet wearers per film,** drawn with the seed 20261231 from the labels alone.
- **One person per track.** In the pictures around a frame every track belongs to one person, the one with the largest overlap. A second person cannot borrow the looks of the first.
- **Three looks are close to what the program does, but not the same.** The program judges a person once per second and looks at the judgements of the last 3 seconds. After three seconds these are four, and three of the four must say "no hard hat"; it needs at least three judgements, otherwise it stays silent. The test has three looks within two
  seconds: two of three are enough, with two looks both must agree, with one look that one decides. So the test calls people about whom the program would still be silent. And the program looks again and again as long as a person is in the picture, the test only once. The marks therefore speak about one moment, not about alerts per hour.

### The five marks

For version 5 with three looks. The numbers are those of the fourth test.

1. at least 60% of the heads without a hard hat found;
2. at most 5% of the helmet wearers wrongly called;
3. at least 10 points more found than version 3 on the same frames, with a 95% range above zero (drawn again by film and stretch of time);
4. at most 10 calls per 100 frames that fit no labelled person;
5. at least 5 pictures per second for the whole program over 10 minutes on the laptop (Iris Xe), with nothing else running.

**Enough cases.** Marks 1 to 3 get a verdict only with at least 60 heads without a hard hat from 30 people in 6 films, and 300 counted wearers from 75 people in 8 films. If the frames give fewer, all usable reserves join. If that is still not enough, counts are given and no percentages. If one person makes up more than 20% of the cases, the
share in which every person counts once decides.

**This test is easier than the fourth in places, and every report of its result says so.** Three looks help mark 2. Marks 1 and 4 become easier through the way of counting, not through a better program: a call now fits a person by the head as well, and frames with a tall head, where most double boxes were, are gone. How much this makes up
is written below under "The fourth test counted in the new way". The single frame stands beside every mark, and version 4 stands beside version 5 in every table, counted in the same way. All versions are counted once more as in the fourth test (by the body box alone, single frame).

**Also given:** every film on its own; the mean over the films; mark 4 without the exceptions for small people and "ignore" areas; the place of every call that fits nobody; and the photos of cloth head coverings, repeated as a check. For version 5 each photo is first put into the middle of a grey picture of 1920 x 1080, so that
"too close" is measured against the size of a real camera picture. The fourth test did that for the finder only. Heads that cannot be judged are counted.

### Scoring once, and what may be repeated after a crash

`python -m tools.eval_fifth` does this, in this order:

1. It checks that everything is there and committed. If not, it stops, and nothing has started.
2. It stores a note in `results/fifth_version_started.json`: time, commit, and the checksums of labels, pictures list, models and limits.
3. It judges all frames and stores the result in `results/fifth_version.json`. Nothing is printed before that.
4. It does the check on the photos and stores it in `results/fifth_version_photos.json`.

- **Crash after step 2 and before the result is stored:** the scoring may be started again with `--again "what went wrong"`. The note must be committed first. Labels, pictures, models and limits must be the same as at the first start; the program compares the checksums and refuses otherwise. Only the cause of the crash may be repaired in the
  programs, not the way of counting. The result lists every start with its commit and reason, so that anybody can see what was changed between them.
- **Crash during the photos:** the main result stands and is not computed again. Only the photo step may be repeated: `python -m tools.eval_fifth --photos`.
- **Once the main result is stored, nothing of it may be repeated,** for no reason, not even a mistake found later. A mistake is reported beside the result.

### Afterwards

No label, limit or model is changed after the scoring. A missed mark is reported as missed. The films then become development material.

### The fourth test counted in the new way

Computed at 06:32 on 28 December 2026 with `python -m tools.recount_fourth` (`results/fourth_recounted.json`). Version 4 on the 120 frames of its own test, one change after the other. The first row repeats the published result. Nothing is scored again and no mark of the fourth test changes.

| Counted like this | Frames | Heads without a hard hat found | Wearers wrongly called | Calls that fit nobody | Per 100 frames |
|---|---|---|---|---|---|
| as in the fourth test: by the body box, one frame | 120 | 64 of 78 | 46 of 522 (8.8%) | 37 | 30.8 |
| a call fits by the head as well | 120 | 71 of 78 | 47 of 522 (9.0%) | 31 | 25.8 |
| and no frame with a tall head, by the label or the finder | 71 | 27 of 28 | 40 of 459 (8.7%) | 8 | 11.3 |
| and at most 100 wearers per film | 71 | 27 of 28 | 23 of 159 (14.5%) | 8 | 11.3 |
| and three looks | 71 | 26 of 28 | 17 of 159 (10.7%) | 7 | 9.9 |

- **Mark 4 becomes about three times easier without any change to the program.** The same version 4 that missed it with 31 calls would just meet it with 9.9. So a met mark 4 is no proof that version 5 is better. What shows that is the number of version 4 on the same new frames, counted in the same way. It stands beside version 5 in the result.
- Mark 1 becomes easier, too: 82% become 93%. Seven heads had been called, but counted as missed because the body box had another shape; most of the other misses go with the frames that are left out.
- Mark 2 does not become easier through the counting: 8.8% become 10.7%, because the largest film, in which version 4 did well, weighs less.

### Corrections to earlier sections

Written at 06:34 on 28 December 2026. The earlier sections stay as they were written.

- **"16 of 1181 wearers wrongly called" does not belong to the limit 0.59.** The 16 come from limits between 0.64 and 0.71, one for each place, chosen for a comparison at equal numbers of heads. With the final limit 0.59 there are 23 wrong calls, 361 of 521 heads found and 39 calls that fit nobody. And 0.59 was chosen on all places together. If the same rule is
  applied to the other places only, as it would be for a new place, there are **27 wrong calls**, 362 heads found and 42 calls that fit nobody; from the single frame 41, 364 and 38. The 27 are the fairest figure for what to expect: 2.3% of all labelled wearers. This lies within the range in the table of chances, so the chances stay as they are.
- **The limit.** "Two sentences written before disagree. The stricter one is used" was not exact. The rule with an aim of 2.5% was written at 01:45, the sentence with 5% at 03:11. By the order in time the later one would count, and the limit would be 0.40. The lower aim was taken after both results were known. "Stricter" holds for the aim only: it
  makes mark 2 easier to meet (23 instead of 46 wrong calls) and mark 1 harder (361 instead of 383 heads). The limit stays 0.59.
- **The speed condition is not met yet.** It asked for a trial on a busy computer. The trial ran at 30% load for one minute. It counts as met only after the ten-minute run.
- **"Because that is what the program does"** is wrong for three looks. The differences are listed in the plan above. A test had hidden them by shortening the window of the program's rule; it now shows them.
- **"No model runs on them before the scoring"** was wrong as well, because the finder helps to draw the frames.
- **Two people with one track.** In 2 of the 494 development frames two found people took the looks of the same track. With one person per track three of these six people lose their other looks. One call that fits nobody disappears (39 become 38); wrong calls and heads found do not change. The stored development results are not computed again.
- **The used films have no gaps.** The largest step between two pictures is 0.04 seconds in all 16, so the way pictures were counted before put none of them into a wrong place.

### How many cases to expect

Written at 06:34 on 28 December 2026, after the rule for short films. From the counts that an AI assistant made by eye on small still pictures before any download, scaled to the number of frames each film gives. No frame has been seen.

| Film | Length | Frames | Reserves | Wearers (people) | Without a hard hat (people) |
|---|---|---|---|---|---|
| Sidewalk shed, New York | 0:31 | 10 | 0 | 48 (8) | 12 (10) |
| Subway site, Manila | 0:47 | 15 | 0 | 64 (15) | 53 (12) |
| Chernobyl | 1:27 | 20 | 0 | 64 (7) | 0 |
| City archive, Cologne | 4:41 | 20 | 20 | 57 (12) | 0 |
| School, Palawan | 0:58 | 19 | 0 | 56 (14) | 2 (1) |
| Bamboo scaffold, Hong Kong | 1:19 | 20 | 0 | 52 (6) | 0 |
| Site in Tampere | 1:22 | 20 | 0 | 41 (8) | 0 |
| Tram site, Saint-Étienne | 2:52 | 20 | 20 | 39 (4) | 0 |
| Scaffold, Paris | 9:48 | 20 | 20 | 20 (1) | 17 (1) |
| Square, Paris | 0:50 | 16 | 0 | 9 (3) | 55 (12) |
| Street works, Ljubljana | 1:04 | 20 | 0 | 0 | 67 (8) |
| Tent frame, Äänekoski | 2:51 | 20 | 20 | 0 | 147 (14) |
| Night work, New York | 0:29 | 9 | 0 | 13 (4) | 0 |
| Bridge, Santos | 1:12 | 20 | 0 | 37 (18) | 0 |
| House demolition, Kolkata | 0:48 | 15 | 0 | 0 | 44 (not counted) |
| **Sum** | | 264 | 80 | **499 (100), 12 films** | **397 (58 and those in Kolkata), 8 films** |
| **Needed** | | | | 300 (75), 8 films | 60 (30), 6 films |

- **Bare heads are plenty: more than six times the minimum, twice the people.** The number of films is thin: 8 of 6, but the school shows one such person for a few seconds, and all frames in Kolkata may be unusable because one figure may be a child. Without these two exactly 6 are left.
- **Wearers have a margin of two thirds, but the number of different people is thin:** 100 of 75. If the labeller can judge only three quarters of the people seen in the stills, the minimum is just met. The bridge in Santos, 18 people in short shots, matters most.
- **Eleven of the fifteen films have no reserves,** so every unusable frame there is lost.
- **So two or three more films would be sensible:** one or two with at least 10 different people in hard hats each, and one with several bare heads.

### Rehearsal of the whole chain

Done between 06:35 and 07:00 on 28 December 2026 in a separate copy of the repository, with 13 made-up films cut from used ones and labels made up by a program. **Its numbers mean nothing and are not stored here.** The list of films had clips of 22 to 131 seconds, one as Ogg video, one with two gaps of about 0.4 seconds, one in 3840 x 2160
and two in AV1.

- **It ran to its end:** drawing, labels through the same commands as real ones, the author's sheet with one head named wrong, `--check`, scoring, photos, marks. Both ways the minimum counts can turn out were run: verdicts, and counts only.
- **Gaps:** in the clip with gaps all stored pictures were compared with the film at their own time, and none was in a wrong place. In a second clip with three gaps the old functions put 67 of 97 pictures into the wrong place, the new ones none.
- **Crashes on purpose:** ended while judging frames, the program refused to start again without a reason and then went on. Ended during the photos, the main result stayed unchanged, and the photos could be repeated.
- **Photos:** 58 of 58 could be judged by version 5. Without the grey surround 50 of them were too close.
- **One mistake was found:** a film of which no frame could be used still counted as one of the 12. It no longer does.
- **What it showed about short films:** in clips with people near the camera the rule about tall heads takes many seconds away. Two clips gave 11 of 20 and 8 of 13 frames. So the numbers of frames in the table above are the most a film can give.

**Speed measured (28 December 2026, 07:48 to 08:08).** Ten minutes each on a quiet laptop (processor 1 to 2% busy before the start), Iris Xe, Malta 1 as a stream: version 5 reads 8.9 pictures per second on average, version 4 reads 16.6 (`results/program_speed_5.json`,
`results/program_speed.json`). Mark 5 is met by both, and the network of version 5 stays. Version 5 is uneven: single minutes lie between 4.1 and 15.2 pictures per second, two of the ten below 5. The larger second step runs once per person and second, so crowded minutes are slower.

### Result of the fifth test

Scored once, at 15:06 on 28 December 2026, with the command and the files fixed before (`results/fifth_version.json`, one start, no crash). 18 films, 270 frames drawn, **225 frames scored** with 370 heads without a hard hat (91 people, 10 films) and 443 helmet wearers (134 people, 14 films). Three films were
added to the 15 of the table above before anything was downloaded, as proposed there: a station in Manila, the concreting at a museum in Cologne and a school repair in Indonesia.

| Mark | Three looks | 95% range | Single frame | |
|---|---|---|---|---|
| 1, at least 60% of the heads found | 290 of 370, 78% | 61 to 86% | 290 of 370, 78% | met |
| 2, at most 5% of the wearers called | 16 of 443, 3.6% | 1.3 to 6.4% | 16 of 443, 3.6% | met |
| 3, at least 10 points more than version 3 | 12.7 points | 5.8 to 30.9 | 20.5 points | met, but only with the film from Ljubljana |
| 4, at most 10 calls per 100 frames that fit nobody | 4.0 | | 2.2 | met |
| 5, at least 5 pictures per second | 8.9 over ten minutes | single minutes 4.1 to 15.2 | | met |

- **How sure is it?** The marks ask for the values, and only mark 3 asks for a range. The range of mark 2 reaches above 5%, the range of mark 1 ends just above 60%. Other films could give another verdict.
- **Mark 3 hangs on one film.** Without Ljubljana version 5 leads by 9.3 points, and the mark would be missed. Without any other single film all marks hold.
- **Mark 2 counts helmets that the program never saw as correct.** It found 340 of the 443. 16 of 340 is 4.7%.
- **Every person counted once:** 69% of the heads found, 3.9% of the wearers called. **Every film counted once:** 75% and 3.6%.
- **One film gives 156 of the 370 heads,** and it does not show a building site but volunteers who put up a tent. Without it 155 of 214 are found (72.4%), and version 3 finds 114.
- **Few films show both kinds of heads.** In the six that do, 104 of 153 bare heads are found (68%). In the four with at least ten of each kind it is 47 of 80 (59%).
- **A third of the people count in no mark.** For 409 of the 1,222 people of 80 px or more the labels say "cannot tell". The program called 54 of them.
- **18 films are not 18 places:** two each come from New York, Paris, Cologne and the subway works in Manila.
- **Three looks changed little.** They took away 5 wrong calls and brought 5 others, 3 heads were found more and 3 fewer, and there are 9 instead of 5 calls that fit nobody. The gain seen in development did not come back.
- **Version 4 on the same frames,** counted in the same way: 301 heads found (81%), 55 wearers called (12.4%), 8 calls per 100 frames that fit nobody. Version 5 finds 11 heads fewer and makes less than a third of the wrong calls.
- **Frames.** Eight of the 18 films gave fewer frames than planned because of heads near the camera, one because of fades. Of the 938 seconds at which the finder looked, 585 were passed over because it placed a head taller than 15% of the picture. In the archive film only 4 of 20 frames could be used. So the test says little about people close to the camera.
- **The photos of cloth head coverings:** 58 of 58 are called when the place of the head is given. The finder places 52 of these heads by itself, and all 52 are called.

**The errors one by one.** An AI assistant looked at each of them on enlarged cut-outs after the scoring; the list is in [fifth_test_errors.json](fifth_test_errors.json).

| 64 people without a hard hat who were not found | |
|---|---|
| mostly hidden by other people | 21 |
| partly hidden by a digger shovel, a barrier, scaffold poles, a car or a window | 21 |
| small, 82 to 104 px, in the background | 8 |
| taken together with a neighbour: one box for two people, or the head of the neighbour | 8 |
| in plain view, but dark, blurred or on a scooter | 4 |
| found and called, but with a box just under 80 px, which does not count | 2 |

| 16 heads that were found and judged to be a hard hat (9 people) | |
|---|---|
| white knit cap, yellow or camouflage cap (3 people) | 7 |
| short or smooth hair | 5 |
| one worker who bends down | 4 |

| 16 helmet wearers wrongly called (15 people, 7 films) | |
|---|---|
| the edge of the picture cuts the helmet off or touches it | 4 |
| helmet 16 to 37 px wide, blurred or behind a fence | 4 |
| head bent forward, helmet well visible | 3 |
| in the shade or against the light | 2 |
| the program looked at another place (a camera held above the head; the chest) | 2 |
| ear muffs cover half of the helmet | 1 |

The 9 calls that fit nobody all show real people: six times the same worker who bends down so far that no head can be seen, twice one box around two people, once somebody half hidden by a barrel. No thing was called. By the recount below none of these people wears a hard hat; the labels say "cannot tell" for them or have them in another box.

**Counted again by somebody else.** On the same day another AI assistant, which had not taken part, ran the locked files on the processor with 32-bit numbers and counted with a program of its own: 288 of 370 heads found, 15 of 443 helmets called, 10 calls that fit nobody, a lead of 12.2 points. All marks hold. The small
differences are borderline heads. It also looked at the labels: of 40 random helmets one should be "cannot tell", and in 30 random frames no clear person of 80 px was without a box. Of the people marked "cannot tell" it would have judged some. With its labels about 74% would be found and 3.7% called. It counts 58 calls about people marked "cannot tell", where the way of counting in the test gives 54. Two things it could not
prove: the order of plan and scoring rests on the dates of the commits, because the branch was not public then; and the author looked at the bare heads only, not at the helmets or the "cannot tell".

### What a sixth version would try

An outlook, nothing of it has been tried. The 18 films are used up now and could serve as development material.

1. **Heads without bodies.** 42 of the 80 missed heads belong to people of whom others or things hide a part. A head that is seen without a body is not used today. It could count as a person of its own.
2. **Two heads in one box.** Where two heads lie in one person box, two people could be made of it (8 misses, 2 calls that fit nobody).
3. **Small people.** Look at the picture once more in parts and at a larger scale. That costs speed: version 5 has only 4 to 15 pictures per second.
4. **No judgement at the edge.** A helmet that touches the edge of the picture could wait for the next look (4 of the 16 wrong calls).
5. **More different caps** among the training pictures, as single photos from many places.
6. **A test of alerts instead of frames.** A camera that does not move, hours instead of minutes, and a count of right and wrong alerts per hour. No film with a free licence that would do was found so far.
