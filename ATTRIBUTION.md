# Credits and licences

| What | Author | Licence | Use here |
|---|---|---|---|
| [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) pictures and boxes | Ultralytics team, November 2026 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Training and validation. Not redistributed here. |
| [Building construction Moira Close Broadwater Farm Haringey 2025 09](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_09.webm) | [Acabashi](https://commons.wikimedia.org/wiki/User:Acabashi) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | First test, then training of the second version. Not redistributed here. |
| [Building construction Moira Close Broadwater Farm Haringey 2025 16](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_16.webm) | Acabashi | CC BY-SA 4.0 | First test, then training of the second version. Not redistributed here. |
| [Building construction Moira Close Broadwater Farm Haringey 2025 20](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_20.webm) | Acabashi | CC BY-SA 4.0 | First test, then training of the second version. Not redistributed here. |
| [Building construction Moira Close Broadwater Farm Haringey 2025 11](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_11.webm) | Acabashi | CC BY-SA 4.0 | Second test. Not redistributed here. |
| [Building construction Moira Close Broadwater Farm Haringey 2025 12](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_12.webm) | Acabashi | CC BY-SA 4.0 | Second test. Not redistributed here. |
| [Building construction Moira Close Broadwater Farm Haringey 2025 19](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_19.webm) | Acabashi | CC BY-SA 4.0 | Second test. Not redistributed here. |
| [Ultralytics](https://github.com/ultralytics/ultralytics) 8.3.253, YOLO11n start weights, ByteTrack implementation | Ultralytics | AGPL-3.0 | Training, export, tracking |
| ByteTrack method | Zhang et al., 2022, [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) | paper | Tracking |
| Box overlap, YOLO label reading, average precision (`sitecam/boxes.py`, `sitecam/metrics.py`), idea of the mutation check | [sg-traffic-camera-analytics](https://github.com/LUOaini1213/sg-traffic-camera-analytics), (c) 2026 LUOaini1213 | MIT, text below | Adapted |
| [MediaMTX](https://github.com/bluenviron/mediamtx) | bluenviron | MIT | RTSP server for the stream test, installed separately |

Any picture made from the films (event pictures, the frames for labelling, animations) is an adaptation: it is under
CC BY-SA 4.0, credited to Acabashi, with the changes named (cut out, scaled, faces blurred, boxes drawn).

The drawings in `docs/img/` are made by `tools/build_rules.py` and contain no frame of the films.

## MIT License (for the parts adapted from sg-traffic-camera-analytics)

Copyright (c) 2026 LUOaini1213

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
