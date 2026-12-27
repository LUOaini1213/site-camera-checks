# All results in full

The [README](../README.md) gives the short form. Every table here is written by `python -m tools.update_readme` from the files in
`results/`, and a test fails if they differ. The rules behind the tables are in [design.md](design.md).

- [Public validation pictures](#public-validation-pictures)
- [First test](#first-test-100-frames-first-version)
- [Second test](#second-test-does-it-help-to-label-some-pictures-of-your-own-site-first)
- [Third version: development](#third-version-development)
- [Speed](#speed)
- [Alerts on the full films](#alerts-on-the-full-films)
- [Stream drops](#three-forced-stream-drops)
- [Training and tests](#training-and-tests)

The three tests of the third version are in the README.

## Public validation pictures

The first version on the 200 validation pictures of Construction-PPE. AP50 is the average precision at 50% box overlap.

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

These figures are a little kind to the model. The epoch that was kept and the score limits behind precision and recall were chosen on the
same 200 pictures. One validation picture shows the same scene as a training picture with another person in it
(`results/split_check.json`); it is kept, because the split is the authors'.

## First test: 100 frames, first version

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

## Second test: does it help to label some pictures of your own site first?

The 100 frames above were cut into windows and used to train on, together with the public pictures. The result was tested on 100 frames from
three other films of the same site.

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

## Third version: development

<!-- auto:third_development -->
**Development only, not a test.** One film at a time was left out, the classifier was trained on everything else, and it judged the heads that the second version of the detector finds in the left-out film.

Heads without a hard hat that were found:

| Film | Without a hard hat | First version | Second version | Colour rule | Second step |
|---|---|---|---|---|---|
| 09 | 22 | 8 | 22\* | 20 | 21 |
| 11 | 8 | 0 | 0 | 4 | 7 |
| 12 | 2 | 1 | 1 | 1 | 1 |
| 16 | 8 | 4 | 8\* | 5 | 7 |
| 19 | 1 | 0 | 0 | 1 | 1 |
| 20 | 0 | 0 | 0\* | 0 | 0 |
| all | 41 | 13 | 31\* | 31 | 37 |

Helmet wearers wrongly called "no hard hat":

| Film | Helmet wearers | First version | Second version | Colour rule | Second step |
|---|---|---|---|---|---|
| 09 | 63 | 7 | 0\* | 15 | 3 |
| 11 | 73 | 3 | 0 | 8 | 0 |
| 12 | 46 | 1 | 0 | 2 | 0 |
| 16 | 53 | 2 | 0\* | 14 | 5 |
| 19 | 74 | 6 | 0 | 18 | 3 |
| 20 | 124 | 10 | 0\* | 18 | 8 |
| all | 433 | 29 | 0\* | 75 | 19 |

\* The second version of the detector was trained on the frames of films 09, 16 and 20, so its figures there, and in its total, say nothing.

* The limit is 0.20: the lowest one that calls at most 5% of the helmet wearers wrongly. It was chosen on these same scores. With the limit for each film chosen on the other five films, 37 of 41 are found and 23 of 433 helmet wearers wrongly called.
* The 41 cases belong to few people, and the same workers appear in several films. This table is likely to look better than a new site would.
* Trained on 433 heads with and 41 without a hard hat from the films, 1154 and 442 from Construction-PPE, and 916 and 1145 from Open Images.
* On the 200 public validation pictures it finds 135 of 140 heads without a helmet and wrongly calls 11 of 264 helmets.
<!-- /auto -->

## Fourth version: development

<!-- auto:fourth_development -->
**Development only, not a test.**

**The new finder with the second step of the third version.** Its limits were chosen on these frames in a trial before. The code of this repository gives the same counts as the trial.

With 32-bit numbers:

|  | Malta: heads without a hard hat found | Film 35: found | Malta: helmet wearers wrongly called | Film 35: wrongly called | Calls that fit no labelled person |
|---|---|---|---|---|---|
| Third version | 239 of 413 (58%) | 20 of 25 (80%) | 4 of 50 (8%) | 5 of 211 (2%) | 17 + 3 |
| Third version with lower finder limits | 283 of 413 (69%) | 22 of 25 (88%) | 5 of 50 (10%) | 7 of 211 (3%) | 22 + 8 |
| New finder, second step of the third version | 317 of 413 (77%) | 23 of 25 (92%) | 4 of 50 (8%) | 7 of 211 (3%) | 21 + 6 |

In the number format of the program (16 bits for both finders on the built-in graphics):

|  | Malta: heads without a hard hat found | Film 35: found | Malta: helmet wearers wrongly called | Film 35: wrongly called | Calls that fit no labelled person |
|---|---|---|---|---|---|
| Third version | 235 of 413 (57%) | 20 of 25 (80%) | 4 of 50 (8%) | 5 of 211 (2%) | 18 + 3 |
| Third version with lower finder limits | 279 of 413 (68%) | 22 of 25 (88%) | 4 of 50 (8%) | 7 of 211 (3%) | 25 + 8 |
| New finder, second step of the third version | 312 of 413 (76%) | 23 of 25 (92%) | 4 of 50 (8%) | 6 of 211 (3%) | 23 + 7 |

In Malta 79 of the 498 heads were placed from the points of the second network, 11 of them from the shoulders only. Without the shoulders 316 heads would be found.

**The second step, trained again.** One film at a time was left out (both Malta films together, both parts of film 35 together). A classifier trained on everything else judged the heads that the new finder cut out of it.

| Film | Heads without a hard hat | Old second step: found | New: found | Limit the other films would give | Helmet wearers | With a judged head | Old: wrongly called | New: wrongly called |
|---|---|---|---|---|---|---|---|---|
| 09 | 22 | 22\* | 21 | 0.33 | 63 | 59 | 2\* | 6 |
| 11 | 8 | 8\* | 6 | 0.38 | 73 | 61 | 0\* | 1 |
| 12 | 2 | 2\* | 2 | 0.38 | 46 | 42 | 1\* | 1 |
| 16 | 8 | 8\* | 6 | 0.34 | 53 | 49 | 3\* | 5 |
| 19 | 1 | 1\* | 1 | 0.34 | 74 | 62 | 4\* | 5 |
| 20 | 0 | 0\* | 0 | 0.33 | 124 | 117 | 2\* | 6 |
| 35, both parts | 25 | 23 | 23 | 0.53 | 211 | 193 | 6 | 4 |
| Malta, both films | 413 | 312 | 301 | 0.35 | 50 | 39 | 4 | 3 |
| all | 479 | 376\* | 360 |  | 694 | 622 | 22\* | 31 |

\* The old second step was trained on films 09 to 20, so its figures there, and in its total, say little.

* The limit is 0.36: the lowest one at which at most 5% of the 622 helmet wearers with a judged head are wrongly called. It was chosen on these same scores. With the limit for each film chosen on the other films, 361 of 479 heads are found and 32 helmet wearers wrongly called.
* Of the 112 misses in Malta 52 are people the finder did not see, 5 are heads it did not place, and 55 were judged to be hard hats.
* Trained on 694 heads with and 479 without a hard hat from the films, 1154 and 442 from Construction-PPE, and 916 and 1145 from Open Images.
* On the 200 public validation pictures it finds 132 of 140 heads without a helmet and wrongly calls 9 of 264 helmets.

**Repairs against calls that fit nobody,** each film judged by classifiers that have not seen it. The numbers under the films are such calls.

| Repair | 09 (31 frames) | 11 (33 frames) | 12 (35 frames) | 16 (29 frames) | 19 (32 frames) | 20 (40 frames) | 35 (100 frames) | Malta (74 frames) | All | Per 100 frames | Heads found (Malta) | Helmet wearers wrongly called | Meets the rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| As it is | 9 | 4 | 1 | 0 | 1 | 1 | 6 | 20 | 42 | 11.2 | 360 (301) | 31 of 622 |  |
| "Not a head" as a third answer | 5 | 4 | 1 | 0 | 1 | 0 | 4 | 18 | 33 | 8.8 | 358 (300) | 29 of 611 | no |
| Higher score for people only the pose network sees | 7 | 4 | 1 | 0 | 1 | 0 | 5 | 20 | 38 | 10.2 | 359 (300) | 31 of 622 | no |
| One box per person | 9 | 3 | 0 | 0 | 0 | 1 | 6 | 18 | 37 | 9.9 | 356 (298) | 31 of 620 | no |

The rule was written down before the repairs were computed: at most 10 per 100 frames and at least a quarter fewer, at most 5% of the helmet wearers called, at most 3 points of the heads lost. None meets it, so the program stays as it is.
<!-- /auto -->

## Speed

Time per head for the second step:

<!-- auto:headcheck_speed -->
| Way of running it | Median time per head | 95 of 100 heads within |
|---|---|---|
| onnxruntime on the processor | 52 ms | 53 ms |
| openvino on the processor | 43 ms | 44 ms |
| openvino on the built-in graphics | 19 ms | 19 ms |

One computer (11th Gen Intel(R) Core(TM) i7-11370H @ 3.30GHz, 3 threads). Other programs used 1% of the processor just before. One head per person and second is judged.
<!-- /auto -->

The detector at 1280 x 736:

<!-- auto:speed -->
**Pending.** Will be measured with the trained model.
<!-- /auto -->

## Alerts on the full films

Frame by frame, with a timer, and with tracking:

<!-- auto:alerts -->
Counted with the first version on films 09, 16 and 20. The table shows how many alerts there are, not how many are right.

| Item | Every frame | Timer, no tracking | Tracking and 3 s in a row | At most 10% of the first? |
|---|---|---|---|---|
| no helmet | 4710 | 154 | 58 | pass |
| no vest | 1303 | 101 | 10 | pass |
<!-- /auto -->

## Three forced stream drops

<!-- auto:drops -->
| What was broken | Switched off for | Recovered | Seconds until a new picture | Attempts | Within 15 s |
|---|---|---|---|---|---|
| camera stops sending | 5.0 s | yes | 3.6 | 5 | pass |
| camera and server go away | 5.5 s | yes | 1.6 | 2 | pass |
| picture freezes | 8.0 s | yes | 1.0 | 1 | pass |
<!-- /auto -->

"Seconds until a new picture" counts from the moment the stream was switched on again. No detector is involved. One run on one computer, with
sender, server and reader on the same machine.

## Training and tests

<!-- auto:training -->
First version: 100 epochs with batch size 8 took 76 minutes and used at most 2.3 GB of a 4 GB graphics card.
<!-- /auto -->

<!-- auto:tests -->
131 of 131 deliberate mistakes planted in the code were caught by the tests (`results/mutation_check.json`).
<!-- /auto -->
