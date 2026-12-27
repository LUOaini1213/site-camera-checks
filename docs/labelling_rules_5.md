# Labelling rules for the test of the fifth version

This file is complete. Whoever labels needs no other text. It counts for this test only and differs in some points from [labelling_rules.md](labelling_rules.md), the rules of the earlier tests.

The task: on every picture box each person who is large enough, say whether there is a hard hat on the head, and give each person a number.

## 1. What you may not look at

You must not know what any program says about these pictures. So:

- do not run a detector or a classifier on them;
- do not open `results/`, `runs/`, `var/events` or `data/heads`, and do not read `docs/design.md`;
- do not try to reach a number of cases. Whether there are enough is not your concern.

Do not write down names of people, not even if a title shows one. Write only what can be seen: "grey cap", "orange jacket".

## 2. Which pictures

The list is `data/frames_manifest_5.json`, the pictures are `data/frames/<name>.jpg`, all 1920 x 1080. Pictures with `"reserve": true` are labelled only when another picture of the same film is unusable. This command says what is left to do and what is wrong with the labels so far. It shows nothing about any program:

```
python -m tools.eval_fifth --labels
```

The pictures in `data/frames/looks/` show the same moments a little earlier or later. **Do not use them to judge a head.** You may use them, and the other pictures of the film, to give people their numbers.

## 3. Is the picture usable?

Mark it as unusable, with one of these reasons, and label nothing on it:

| Reason | When |
|---|---|
| `title` | a title card or a picture made of text or graphics |
| `blend` | two scenes lie on top of each other |
| `child` | a child can be recognised, no matter how small or where. If you really cannot tell whether somebody is a child or an adult: unusable |
| `tall_head` | a head is taller than 15% of the picture: the whole head, from the top to the chin, is more than 162 px tall or more than 121 px wide. The same holds for a helmet shell more than 121 px wide |
| `nobody` | nobody in it is 80 px tall or more |

If several fit, take the first one in the table. A small title in a corner or a line of text at the bottom does not make a picture unusable. Label it as if the text were not there.

"Nobody" is your own decision from the picture. If a person of 80 px is hard to see, dark, half hidden or seen from behind, the picture is usable and the person is boxed. Such people are the reason for the test: a program may have missed them.

## 4. Which people

Measure the visible height in pixels.

| Visible height | What to do |
|---|---|
| 80 px or more | box the person |
| 70 to 79 px | box the person as well, with the true size. Such people are not scored |
| under 70 px | no box |

- **Box** all of the person that can be seen, from the top of the hat or hair to the feet. Do not guess hidden legs. Leave out tools, ladders and shadows.
- **Everybody counts:** workers, visitors, people walking past, drivers in a cab, people behind a fence or behind glass.
- Cut off by the edge of the picture: box up to the edge.
- Only legs, hands or arms can be seen: also a person, without a head box.
- Behind bars, nets or scaffolding: what can be seen through the gaps counts as seen.
- **No box** for reflections, posters, screens, dummies, jackets on a hook, or hard hats without a head in them.
- **Crowds:** box everybody whose outline you can follow. Where people cannot be told apart, put one `ignore` box over that group. Put it over people only, never over empty ground. If only an `ignore` box is left and nobody could be boxed, the picture is unusable (`nobody`).

## 5. The head: three answers

**Judge from this one picture.** Do not take over the answer from another picture of the same person. If you cannot name what you see (a brim, a hard edge, hair, cloth), the answer is "cannot tell". That costs nothing. A wrong guess does.

**`helmet`:** a hard shell worn on the head, in any colour, also with ear muffs, a lamp, stickers or a cloth under it. Helmets of firefighters, climbers, miners and forestry workers count as well. **Box only the shell with its brim,** not the face, the ear muffs or a cloth that hangs down.

**`no_helmet`:** hair, a bald head, a cap, a woollen hat, a straw hat, a hood, a head scarf, a headband, or only ear muffs. Also when the hard hat is in the hand or hangs on the back. **Box the whole head,** from the top of the hair or hat to the chin. Leave out the part of a scarf that lies on the shoulders.

**Cannot tell:** draw the person and no head box. For example: the head is hidden, outside the picture, too dark or too blurred.

| What you see | Answer |
|---|---|
| a bright hat | the colour alone says nothing. A smooth round shell with a brim or a straight lower edge is a `helmet`. A long peak in front with cloth or a strap behind is a cap: `no_helmet`. Otherwise cannot tell |
| a dark round head | hair or wool can be seen: `no_helmet`. A hard edge or a shine on a shell: `helmet`. Otherwise cannot tell |
| a hood | soft outline: `no_helmet`. A brim or shell comes out under it: `helmet`. Bulging without a hard edge: cannot tell |
| a welding mask | with a shell above it: `helmet`. With hair or cloth above it: `no_helmet`, box the head with the mask. Only the front of the mask: cannot tell |
| a soldier's steel helmet, a bicycle or motorcycle helmet | cannot tell, and write down where |
| the top of the head is cut off by the edge | forehead up to the hair can be seen: `no_helmet`. A brim can be seen: `helmet`. Otherwise cannot tell |
| somebody bends down, only the top is visible | hair: `no_helmet`. A smooth shell: `helmet`. Otherwise cannot tell |
| only a hard hat shows, the body is hidden | if the visible part is 70 px or taller, box it as a person with a `helmet`. Otherwise nothing |

Vests are not labelled in this test.

## 6. Numbers for people

- Every person box has a number (`who`), also without a head box. The same person has the same number in all pictures of a film. In one picture a number is used once.
- Go by clothes, build, place and work. **When in doubt whether two are the same person, give them the same number.** A new number needs a clear difference, or both in one picture.
- Numbers count per film. Start each film at the next full hundred: 101, 201, 301 and so on.
- Keep a list for each film while you work: number, hat and clothes, where and when.

## 7. How to store a label

Write one draft file per picture. The numbers are pixels of the 1920 x 1080 picture: left, top, right, bottom. This is only an example:

```json
{"done": true, "unusable": false,
 "people": [
  {"box": [655, 205, 890, 895], "who": 101, "head": "no_helmet", "head_box": [765, 210, 860, 320]},
  {"box": [1060, 380, 1410, 1010], "who": 102, "head": "helmet", "head_box": [1180, 384, 1270, 440]},
  {"box": [300, 400, 360, 520], "who": 103, "head": null}],
 "ignore": [[1500, 300, 1720, 410]]}
```

For an unusable picture: `{"done": true, "unusable": true, "why": "title"}`

`"head": null` means "cannot tell". **`"done": true` says that you have finished this picture. Without it the label does not count,** and the test does not start.

```
python -m tools.draft_labels grid <name>                 # the whole picture with a pixel scale -> var/draft/
python -m tools.draft_labels crops <name> "[[655,205,890,895]]"   # rough boxes enlarged, with a scale; read the exact edges here
python -m tools.draft_labels save <name> draft.json      # checks the file and stores it in data/labels/ai_draft/
python -m tools.draft_labels overlay <name>              # the stored boxes drawn on the picture
```

A person box should be right to a few pixels, a small head box to 2 pixels. Always look at the overlay, and correct what is off.

## 8. The second pass

A second reader, or an assistant in a new session, checks every picture. Section 1 holds for the second pass, too.

1. **Missing people:** look at the picture first and note how many people of 80 px or more there are and where. Then compare with the overlay. Add who is missing, delete what is not a person.
2. **Heads:** judge every head again from an enlarged cut-out before looking at the stored answer. Where the two differ, look at the picture once more. `helmet` or `no_helmet` stays only if you can say what you see. Otherwise it becomes "cannot tell".
3. **Numbers:** put the cut-outs with the same number side by side. Split two people who share a number, join one person with two numbers. When in doubt they stay joined.
4. **Unusable pictures:** look at every reason again.

At the end `python -m tools.eval_fifth --labels` must say that nothing is left.

## 9. What to report

For each film: how many pictures, how many of them unusable and why, how many person boxes, `helmet`, `no_helmet` and "cannot tell", and how many different people with and without a hard hat. Then every change of the second pass with its reason, soldiers' or bicycle helmets, and whether you saw any output of a program.
