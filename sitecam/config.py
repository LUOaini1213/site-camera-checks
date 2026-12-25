"""Fixed numbers of the system. They were written down before any accuracy figure existed
(see docs/design.md) and are the only place these values are set.
"""
from __future__ import annotations

# Class order of the Construction-PPE dataset (its data.yaml).
NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person", "no_helmet", "no_goggle",
         "no_gloves", "no_boots", "forklift", "no_vest"]
HELMET, VEST, PERSON, NO_HELMET, NO_VEST = 0, 2, 5, 6, 11
# Classes that can be judged on the site videos; the other seven are only scored on the dataset.
SITE_CLASSES = {"Person": PERSON, "helmet": HELMET, "no_helmet": NO_HELMET, "vest": VEST, "no_vest": NO_VEST}

# People shorter than this in a 1920x1080 picture are not judged: a helmet is about 1/8 of body
# height, so 80 px of person leaves about 10 px of helmet.
MIN_PERSON_PX = 80
FRAME_W, FRAME_H = 1920, 1080

# Detector input for 16:9 pictures (both sides must be multiples of 32).
SITE_INPUT = (736, 1280)
NMS_IOU = 0.6
LOW_CONF = 0.10          # what the tracker is allowed to see; ByteTrack uses weak boxes too

# "Several seconds in a row"
PROCESS_FPS = 5.0        # frames per second taken from the stream
HOLD_S = 3.0             # missing for this long before one alert
MAX_GAP_S = 1.0          # longer without evidence than this ends the run
REARM_S = 10.0           # seen wearing it for this long before the same person can alert again
TIMER_S = 10.0           # the simple method: at most one alert per camera in this many seconds

# Second look at every head (docs/design.md, "Third version")
CUT_SIDE = 1.8           # side of the square that is cut out, in head sizes
CUT_ABOVE = 0.25         # how far the square starts above the top of the head box, in head sizes
CUT_PX = 224             # the square is scaled to this
MIN_HEAD_PX = 12         # smaller heads in a 1920x1080 picture are not judged
JUDGE_EVERY_S = 1.0      # one judgement per person in this time
MIN_VOTES = 3            # judgements needed in the last HOLD_S seconds before a majority counts

# Scoring of the labelled video frames
IOU_BIG, IOU_SMALL = 0.5, 0.3     # person and vest / helmet and bare head
MIN_CASES = 20                    # fewer labelled cases than this: counts only, no percentage claim
