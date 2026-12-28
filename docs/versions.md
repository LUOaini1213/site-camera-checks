# The versions before the public one, and how the fifth was made

The [README](../README.md) shows the program as it is now and its last test. This page keeps what came before: every test with its misses, and the development of the fifth version. All tables in full are in [results.md](results.md), all plans and decisions with their
dates in [design.md](design.md).

## Fifth version: how it was developed

<!-- auto:fifth -->
**Development figures, not a test.** All 16 films are used up. Each was judged by classifiers that had seen nothing from its place, with the final limit (0.59). The changes: a larger picture network (DINOv2-base); training with cut-outs that are made dark, blurred, grey or turned; one call per person when two heads lie on each other; a head taller than 15% of the picture is "too close to judge"; "not a head" as a third answer; and three looks at a person within two seconds, of which more than half must say "no hard hat".

|  | Heads without a hard hat found | Helmet wearers wrongly called | Calls that fit no labelled person |
|---|---|---|---|
| Six newer films: fourth version, as tested, all heads | 64 of 78 (82%) | 46 of 522 (9%) | 37 (31 per 100 frames) |
| Six newer films: fifth version, three looks | 34 of 48 (71%) | 14 of 493 (3%) | 8 (7 per 100 frames) |
| Six newer films: fifth version, single frame | 34 of 48 (71%) | 16 of 493 (3%) | 8 (7 per 100 frames) |
| All 494 frames: fifth version, three looks | 361 of 521 (69%) | 23 of 1181 (2%) | 39 (8 per 100 frames) |
| All 494 frames: fifth version, single frame | 364 of 521 (70%) | 36 of 1181 (3%) | 37 (7 per 100 frames) |

Heads that are too close are left out of the rows of the fifth version.

* **Three looks are close to what the program does, but not the same.** It judges every person once per second and needs three of four looks within three seconds. The test takes two of three within two seconds, and one look if there is only one. The tests before counted one single frame. The test of this version shows both.
* **These numbers flatter.** The version was chosen four times on the same films, and one rule was changed after its numbers were seen. The fourth version had 5% wrong calls in development and 9% in its test. The limit was chosen on all places together: chosen on the other places only, it gives 27 wrong calls instead of 23.
* **More films of the same kind do not help.** Trained on fewer places, the second step was not worse. What seems to count is variety, not the number of heads.
* These figures are older than the test of this version, whose result is in the [README](../README.md). Every table is in [results.md](results.md).
<!-- /auto -->

## Fourth version: finding more people and more heads

In the third version most misses were people or heads that the detector never found. So a second network now looks for them, and the second step was
trained again with the heads of the Malta films and of film 35. The test was a new one: six films from six other places, chosen from still pictures only.

<!-- auto:fourth_result -->
The fourth version was tested once, on 120 frames from six films from six new places. It found 64 of 78 heads without a hard hat (82%); the third version found 25 on the same frames. But it wrongly called 46 of 522 helmet wearers (9%), where 5% was the mark, and made 31 calls per 100 frames that fit no labelled person, where 10 was the mark. Of five marks set in advance three are met and two are missed.
<!-- /auto -->

<!-- auto:fourth_marks -->
| Mark, set in advance | Result |  |
|---|---|---|
| at least 60% of the heads without a hard hat found | 64 of 78; 82%, 95% range 72 to 96% (heads placed by the plan word by word: 82%) | met |
| at most 5% of the helmet wearers wrongly called | 46 of 522; 9%, 95% range 5 to 28% | **missed** |
| at least 10 points more found than the third version, 95% range above zero | 50 points, 95% range 33 to 77 (heads placed by the plan word by word: 50 points) | met |
| at most 10 calls per 100 frames that fit no labelled person | 30.8; 31.7 if small people and areas marked "ignore" were no exceptions | **missed** |
| at least 5 pictures per second for the whole program over 10 minutes | 16.6 pictures per second over 10 minutes | met |
<!-- /auto -->

All methods on the same frames:

<!-- auto:fourth_methods -->
| Method, on the same frames | Heads without a hard hat found | Helmet wearers wrongly called | Calls that fit no labelled person |
|---|---|---|---|
| **Fourth version** | 64 of 78 (82%) | 46 of 522 (9%) | 37 |
| New finder, second step of the third version | 64 of 78 (82%) | 37 of 522 (7%) | 35 |
| Third version with lower finder limits | 35 of 78 (45%) | 32 of 522 (6%) | 20 |
| Third version | 25 of 78 (32%) | 26 of 522 (5%) | 9 |
| Always alert (simple method) | 64 of 78 (82%) | 340 of 522 (65%) | 89 |
| Never alert (simple method) | 0 of 78 (0%) | 0 of 522 (0%) | 0 |
<!-- /auto -->

What went wrong and what the tables do not show:

<!-- auto:fourth_notes -->
* **Wrong calls on helmet wearers.** An AI assistant looked at all 46. In 38 the program looked at the right head and judged it wrongly: dark or against the light 10, goggles, ear muffs, a lamp or stickers on the helmet 9, small or blurred 6, head bent 4, black-and-white film 2, and 7 with a clear view. In 5 it looked at a sleeve, a back or a neighbour, and in 3 the picture edge cut the helmet off.
* **The limit did not carry over.** It was set so that at most 5% of the wearers in the older films were called. Most of those films show one site. In new places it was too low. The second step trained again also did worse here than the old one: 46 wrong calls against 37, with the same 64 heads found.
* **Calls that fit no labelled person.** Of 37, 18 are second boxes on one person, 16 of them in close-ups where a face fills the picture. 9 are real people whose label has another shape, 2 are arms and 8 are things.
* **Misses.** All 14 are counted as people not found. 6 of them were found and called, but with a box that overlaps the label by less than half. The other 8 are mostly hidden.
* **Few places, uneven.** The 78 heads without a hard hat belong to 49 people and the 522 helmet wearers to 155, but 400 of the wearers are in one film, the station in Japan.
* **Cloth head coverings,** checked again on the 58 photos of the third version: 57 are called when the place of the head is given, as before.
* **Labels.** An AI assistant that had seen no model output drafted them, a second AI pass checked them, and the author looked at the 49 people without a hard hat and named none wrong. Only single frames are tested, not the vote over 3 seconds.
<!-- /auto -->

## Third version: a second look at every head

The second version finds many heads but calls cloth head coverings helmets. So the third version uses the detector only to find heads,
and the second step judges them. The fair rival is the same detector, trained again on the same new pictures.

<!-- auto:third_result -->
In the third version a second small program judges every head that the detector finds. On two short films from another site, in Malta, with at least 50 people without a hard hat, it found 239 of 413 such heads (58%). That misses the 60% set in advance. Its lead of 13 points over a detector retrained on the same pictures misses the 15 asked for. Most misses are people or heads that the detector never found: of the 265 such heads it handed over, 239 were judged correctly (90%). On 100 new frames of the first site, in London, it wrongly called 5 of 211 helmet wearers (2%) and found 20 of 25 heads without a hard hat, against 5 for the second version. But 23 of those 25 show one man.
<!-- /auto -->

<!-- auto:third_marks -->
| Test | Mark, set in advance | Result |  |
|---|---|---|---|
| **A**: two films from Malta, another site | finds at least 60% of the heads without a hard hat | 239 of 413 (58%), 95% range 51% to 65% | **missed** |
| A | at least 15 points more than the rival, a detector retrained on the same pictures | 58% against 45%: 13 points | **missed** |
| **B**: a new film of the first site, London | calls at most 5% of the helmet wearers "no hard hat" | 5 of 211 (2%), 95% range 1% to 4% | met |
| B | precision and recall for "no hard hat" at least 50% each | 71% (20 of 28 calls) and 80% (20 of 25 heads) | met |
| **C**: photos of people with a cloth head covering | calls at least 70% of the heads "no hard hat" | 57 of 58 (98%), when the place of the head is given | met |
| A and B | better than every other method, each at its own limit, on the average of the two | 78% against 72% for the next best | met |

**Precision** is the share of reported cases that are right. **Recall** is the share of real cases that are found.
<!-- /auto -->

All methods on the same pictures:

<!-- auto:third_methods -->
| Method, at its own limit | A: heads without a hard hat found | B: heads without a hard hat found | B: helmet wearers wrongly called | Calls that fit no labelled person, A + B | Balance |
|---|---|---|---|---|---|
| **Third version, second step** | 239 of 413 (58%) | 20 of 25 (80%) | 5 of 211 (2%) | 17 + 3 | 78% |
| Rival: detector retrained on the same pictures | 187 of 413 (45%) | 3 of 25 (12%) | 2 of 211 (1%) | 6 + 0 | 72% |
| Second version | 183 of 413 (44%) | 5 of 25 (20%) | 2 of 211 (1%) | 11 + 2 | 72% |
| Colour rule (simple method) | 266 of 413 (64%) | 24 of 25 (96%) | 65 of 211 (31%) | 34 + 11 | 67% |
| Always alert (simple method) | 337 of 413 (82%) | 24 of 25 (96%) | 194 of 211 (92%) | 44 + 30 | 45% |
| Never alert (simple method) | 0 of 413 (0%) | 0 of 25 (0%) | 0 of 211 (0%) | 0 + 0 | 50% |

"Balance" is the average of the share found in A and the share of helmet wearers left alone in B.
<!-- /auto -->

What the tables do not show at first sight:

<!-- auto:third_notes -->
* **No general win over the rival.** The rival's limit matters. At its lowest limit (0.01) it finds 241 of 413 in A, as many as the second step, and wrongly calls 3 of 211 helmet wearers in B. Its balance is then 78.5%, above the second step's 77.8%. But it finds only 6 of 25 heads without a hard hat in B.
* **B rests on two people.** 23 of the 25 cases show one surveyor (18 found), 2 show another worker (both found). A man in the same shirt as the surveyor is in one training frame, which the rival also saw.
* **Where A fails.** Of the 174 misses 76 are people and 72 are heads that the detector did not find. 26 were wrongly judged to be hard hats, 16 of them on 4 people in yellow or pale baseball caps. 28 of the 50 people were called in more than half of their frames.
* **When it speaks up in A, it is mostly right:** 239 of 260 calls (92%). But 4 of 50 helmet wearers (8%) were wrongly called. These are only 2 people, and all 4 calls concern one of them.
* **Calls that fit no labelled person.** In A these are real people who were too small, partly hidden or boxed differently (16 of the 17 were looked at). In B they are a tripod and, in two frames, birds.
* **C gives the program the place of the head.** By itself the detector finds 34 of the 58 heads, and the second step calls all 34. On the whole photo the second version calls 11 and the rival 30.
* **The colour rule,** which only looks for bright helmet colours, found more in A (64%) but wrongly called 31% of the helmet wearers in B.
* **Only single frames are tested.** On video the majority of the last 3 seconds decides. That vote has not been tested.
* **Labels.** AI assistants that had seen no model output drafted them, and a second AI pass checked them. The author looked at sheets of heads without a hard hat (51 in A, one per person; 25 in B; 59 in C), named none wrong and could not judge number 49, without saying on which sheet. So number 49 of A (one person, 2 frames) and of C are both "cannot tell". Of the 60 photos chosen for C one was left out because the person may not be an adult and one because of this check; 58 were scored.
* The limit of the second step, 0.20, was set on the six training films. The tests were scored once.
<!-- /auto -->

## First and second version

The first version learned from public pictures only and was tested on 100 frames from three London films. These frames then helped to
train the second version, which was tested on 100 frames from three other films of the same site.

<!-- auto:early -->
| Heads without a helmet: right / wrong / missed | First test, 30 cases | Second test, 11 cases |
|---|---|---|
| First version, public pictures only | 12 / 29 / 18 | 1 / 14 / 10 |
| Second version, plus the 100 frames of the first test | trained on these frames | 1 / 0 / 10 |
| Colour rule (simple method) | 23 / 50 / 7 | 6 / 46 / 5 |
| Never alert (simple method) | 0 / 0 / 30 | 0 / 0 / 11 |

* **First version: missed.** For "no helmet" it had a precision of 88% and a recall of 58% on public pictures, but 29% and 40% on the site films. The marks were 50% each. 16 of the 29 false calls are black or dark hard hats taken for hair. 8 of the 18 misses are one man whose dark blue cloth head covering was taken for a helmet.
* **Second version: fewer false calls, not better at finding people.** It said "no helmet" only 3 times in 100 frames. Its one correct call is a passer-by on the road; of the 10 cases on the site it found none. 11 cases are fewer than the 20 asked for, so there is no verdict.
* **Boxes around helmets,** marks 80% precision and 60% recall. First test: 76%, **missed**, and 69%, met. Second test: both versions met both marks.
* The author looked at all of these heads without a helmet and named none wrong. All labels were drafted by an AI assistant and checked by a second AI pass.
<!-- /auto -->

## Weak points of the older tests

<!-- auto:left_out -->
- **People whose head could not be judged are left out:** 113 of 383 in the first test, 50 of 254 in the second, 149 of 612 in test A and 60 of 296 in test B. The first version called 15 of them "no helmet" in the first test; the second step called 12 in A and 1 in B. Nobody knows how many of those calls were right.
- **Only heads without a hard hat were checked by a person.** All other labels rest on AI assistants alone, so recall may look too high.
- **How frames were drawn.** Most frames of the first two tests come from seconds in which a stock person detector saw somebody. That can make recall look better than it is. Share of people found in those frames and in the 20 or so drawn without it: first test 66% and 56%; second test 80% and 77% (second version). The frames of A and B were drawn without any detector.
<!-- /auto -->
- In the London films the "no helmet" cases come from a handful of people. The Malta films show at least 50, but last under four minutes together.
- The films cut and fade between scenes. Each cut ends every track, which a real fixed camera would not do.
