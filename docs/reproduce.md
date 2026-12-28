# Reproduce everything

To run the program you need none of this: `python -m tools.get_models` puts everything it needs into `models/`. This page is for making the networks and the tests again.

Install as in the [README](../README.md). Run all commands from the folder of the repository. Long downloads and trainings go on where
they stopped. Downloads happen only where a line says so.

<!-- auto:to_fetch -->
`tools.fetch_data` downloads about 6.6 GB. The networks that the program needs come much faster with `python -m tools.get_models`; the commands below make them again from the start. Training the first version took 76 minutes on a 4 GB graphics card.
<!-- /auto -->

## First version and first test

```bash
python -m tools.fetch_data             # downloads pictures, films and start weights
python -m tools.pick_frames --extract  # the 115 pictures for labelling
python -m tools.label                  # page for checking and correcting labels
python -m tools.train                  # first version
python -m tools.run_all                # export, results of the first version, numbers on the pages
```

`run_all` covers the first version only.

## Second version and second test

```bash
python -m tools.pick_frames --round 2 --extract
python -m tools.site_windows           # training windows from the frames of the first test
python -m tools.train --name ppe_y11n_640_site --epochs 40 --data data/ppe2/train.yaml --start runs/ppe_y11n_640/weights/best.pt
python -m tools.export_model --run ppe_y11n_640_site --weights last.pt --out ppe2.onnx
python -m tools.eval_validation --run ppe_y11n_640_site --weights last.pt --version 2
python -m tools.eval_site_frames --round 2
python -m tools.eval_site_frames --round 2 --model models/ppe2.onnx --version 2
python -m tools.unclear_heads          # calls about people whose head cannot be judged
```

## Third version and its three tests

```bash
python -m tools.fetch_openimages           # says what each step downloads; then add: labels, credits, pictures
python -m tools.fetch_commons              # the same for the photos of test C; then add: list, previews, chosen
python -m tools.draw_frames_3 a            # frames of test A
python -m tools.draw_frames_3 b            # frames of test B
python -m tools.export_features --download # downloads DINOv2-small and writes it as one ONNX file

python -m tools.found_heads                # heads in the public photos
python -m tools.head_features films
python -m tools.head_features ppe
python -m tools.head_features openimages   # uses the stored review of these heads
python -m tools.train_headcheck            # the second step, its limit, the development table

python -m tools.rival_pictures             # the same pictures for the rival, version 3 of the detector
python -m tools.train --name ppe_y11n_640_v3 --epochs 40 --data data/ppe3/train.yaml --start runs/ppe_y11n_640/weights/best.pt
python -m tools.export_model --run ppe_y11n_640_v3 --weights last.pt --out ppe3.onnx
python -m tools.eval_validation --run ppe_y11n_640_v3 --weights last.pt --version 3

python -m tools.check_copies               # does a test picture repeat a training picture?
python -m tools.eval_third --check         # what is still missing
python -m tools.eval_third                 # stops while results/third_version.json exists
python -m tools.update_readme              # writes the numbers into the pages
```

## Fourth version and its new test

```bash
python -m tools.export_pose            # YOLO11n-pose as one ONNX file; stops if the weights are not the published ones
python -m tools.develop_fourth         # the new finder on the used films, with 32-bit numbers and as the program runs
python -m tools.head_features films_4
python -m tools.train_headcheck_4      # the second step again, its limit, the development table
python -m tools.repair_fourth          # three repairs against calls that fit nobody; none was adopted

python -m tools.draw_frames_4 draw     # frames of the new test
python -m tools.check_sheet 4          # sheets for the author's check of the labels
python -m tools.bench_program          # speed of the whole program, 10 minutes, nothing else running
python -m tools.eval_fourth --check    # what is still missing
python -m tools.eval_fourth            # scores once; stops if a result exists or ever existed
python -m tools.update_readme
```

## Fifth version (development)

```bash
python -m tools.develop_fifth heads    # numbers of the heads of the six newer films, and of additional copies
python -m tools.develop_fifth          # every change on all 16 used films, one film or one place left out; models/headcheck_5.json
python -m tools.export_features --base --download     # the larger picture network, 346 MB
python -m tools.second_step_round numbers small_changed
python -m tools.second_step_round numbers base_plain
python -m tools.second_step_round      # three more ideas for the second step; none was taken
python -m tools.three_looks            # the pictures around every labelled frame of the used films
python -m tools.second_step_round numbers base_changed
python -m tools.looks_round            # three looks at a person, alone and with the other ideas
python -m tools.looks_round curve      # do more places help?
python -m tools.looks_round fix        # the files that go into the test: models/headcheck_5.json and headcheck_5a.json
python -m tools.looks_round speed      # may the larger network be used? one minute, on a quiet computer
python -m tools.recount_fourth         # the fourth version counted in the way of the fifth version's test
```

Its test (planned in [design.md](design.md), "the plan that counts"; scored on 28 December 2026). The labelling rules are in [labelling_rules_5.md](labelling_rules_5.md):

```bash
python -m tools.draw_frames_5          # frames, reserves and the pictures around them; nobody looks at them
python -m tools.eval_fifth --labels    # what the labeller still has to do
python -m tools.check_sheet 5          # sheets for the author's check of the labels
python -m tools.bench_program --version 5              # ten minutes; must come before the scoring
python -m tools.eval_fifth --check     # what is still missing
python -m tools.eval_fifth             # scores once; stops if a result exists or ever existed
python -m tools.example_picture        # the picture in the README
```

These commands use the built-in graphics of an Intel processor as `GPU.0`, because the test is scored in the number format of the program.

Two things will not come out exactly the same. The stored reviews of the public heads (`data/openimages_review.json`) belong to the
author's own weights: another training run finds slightly other heads, and the program then stops and says so. And photos that
their authors take down later are missing.

## Data

No training picture and no film is in this repository. The tools download them; the training pictures and films are checked by their SHA-256.

- **Training pictures:** [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) by the Ultralytics team,
  CC BY 4.0: 800 pictures for training, 200 for validation. The authors say that some of them are generated, but not which ones.
- **London films:** eight films of one building site by Acabashi, Wikimedia Commons, CC BY-SA 4.0. Films 09, 16 and 20 were the first test, films 11, 12
  and 19 the second; all six were then used for training. The two parts of film 35 were test B, then training for the fourth version.
- **Malta films:** two films of building work in Mdina by Frank Vincentz, Wikimedia Commons, CC BY-SA 3.0. They were test A, then training for the
  fourth version.
- **Six films of the fourth test,** from Germany, China, Japan, the Philippines, Iran and the Netherlands, all from Wikimedia Commons. They were then
  used to develop the fifth version.
- **18 films of the fifth test,** from 11 countries, all from Wikimedia Commons, named one by one in ATTRIBUTION.md. They have never been used for training.

<!-- auto:photos -->
- **Public photos, for training the third and fourth version:** 812 pictures from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) by Flickr users, listed as CC BY 2.0. 1,500 were drawn at random by their checked labels (hard hat, turban, bandana, baseball cap, knit cap, beanie); not all of them still exist. The detector found 2,695 heads in them. An AI assistant looked at every one and removed 634, among them everybody who might be under 18.
- **Public photos, for test C:** 60 photos of people with a cloth head covering, by 54 uploaders on Wikimedia Commons, each under a free licence; 58 were scored.
<!-- /auto -->

Links, dates and lengths of the films are in the table below, all credits in [ATTRIBUTION.md](../ATTRIBUTION.md).

## Films

<!-- auto:videos -->
| Film | By | Filmed | Length | Used for | Sampled frames with a person 120 px or taller |
|---|---|---|---|---|---|
| [09](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_09.webm) | Acabashi | 15 Apr 2025 | 11 min | first test, then training | 76% |
| [16](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_16.webm) | Acabashi | 12 May 2025 | 6 min | first test, then training | 76% |
| [20](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_20.webm) | Acabashi | 16 May 2025 | 20 min | first test, then training | 62% |
| [11](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_11.webm) | Acabashi | 24 Apr 2025 | 13 min | second test, then training of the third version | 40% |
| [12](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_12.webm) | Acabashi | 6 May 2025 | 15 min | second test, then training of the third version | 51% |
| [19](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_19.webm) | Acabashi | 14 May 2025 | 13 min | second test, then training of the third version | 43% |
| [malta1](https://commons.wikimedia.org/wiki/File:Malta_-_Mdina_-_Lorenzo_Calleja_ditch_-_Il-Foss_tal-Imdina_%28construction%29_01_%281%29_ies.webm) | Frank Vincentz | not stated | 1:44 | test A of the third version, then training of the fourth | not measured |
| [malta2](https://commons.wikimedia.org/wiki/File:Malta_-_Mdina_-_Lorenzo_Calleja_ditch_-_Il-Foss_tal-Imdina_%28construction%29_02_%281%29_ies.webm) | Frank Vincentz | not stated | 2:04 | test A of the third version, then training of the fourth | not measured |
| [35a](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_35_-_part_one.webm) | Acabashi | 20 May 2025 | 14 min | test B of the third version, then training of the fourth | not measured |
| [35b](https://commons.wikimedia.org/wiki/File:Building_construction_Moira_Close_Broadwater_Farm_Haringey_2025_35_-_part_two.webm) | Acabashi | 20 May 2025 | 12 min | test B of the third version, then training of the fourth | not measured |
| [barn](https://commons.wikimedia.org/wiki/File:Fach-Werk._Bau_der_Scheune_aus_Oberbreisig.webm) | Berthold Heizmann, Arpad Konovaloff / LVR-Institut für Landeskunde und Regionalgeschichte | 1997 | 18 min | new test of the fourth version, then development of the fifth | not measured |
| [shijiazhuang](https://commons.wikimedia.org/wiki/File:2021%E5%B9%B41%E6%9C%8815%E6%97%A5_%E5%B0%8F%E6%96%B0%E7%9A%84Vlog_%E8%B5%B0%E8%BF%9B%E7%9F%B3%E5%AE%B6%E5%BA%84%E9%9B%86%E4%B8%AD%E9%9A%94%E7%A6%BB%E7%82%B9_%E5%9C%A8%E8%BF%99%E9%87%8C%E5%8F%88%E8%A7%81%E2%80%9C%E4%B8%AD%E5%9B%BD%E9%80%9F%E5%BA%A6%E2%80%9D.webm) | 中国新闻网 | 15 Jan 2021 | 4:28 | new test of the fourth version, then development of the fifth | not measured |
| [shibuya](https://commons.wikimedia.org/wiki/File:JR%E6%B8%8B%E8%B0%B7%E9%A7%85%E5%B1%B1%E6%89%8B%E7%B7%9A2%E7%95%AA%E7%B7%9A%E3%83%9B%E3%83%BC%E3%83%A0%E6%8B%A1%E5%BC%B5%E5%B7%A5%E4%BA%8B.webm) | RuinDig/Yuki Uchida | 24 Oct 2021 | 3:52 | new test of the fourth version, then development of the fifth | not measured |
| [philippines](https://commons.wikimedia.org/wiki/File:Salaknib_25_-_U_S_Army_Engineers_Construction_Projects_%28958292%29.webm) | U.S. Army 8TSC by Staff Sgt. Tristan Moore | 31 Mar 2025 | 2:56 | new test of the fourth version, then development of the fifth | not measured |
| [bam](https://commons.wikimedia.org/wiki/File:Reconstruction_of_Arg-e_Bam_Citadel_%E2%80%A2_A_City_Reborn_%E2%80%A2_Bam_%E2%80%A2_IRAN.webm) | Oxlaey | 10 Oct 2015 | 4:42 | new test of the fourth version, then development of the fifth | not measured |
| [netherlands](https://commons.wikimedia.org/wiki/File:Hoogtepunt_Boekelosebrug_Beton_Storten_-_N18_Drone_Projects.webm) | N18 Drone Projects - Stichting | 30 Apr 2018 | 3:32 | new test of the fourth version, then development of the fifth | not measured |
| [indonesia](https://commons.wikimedia.org/wiki/File:Super_Garuda_Shield_25_ENCAP_B-Roll_%28975491%29.webm) | U.S. Army photo by Sgt. Nickson Schenk | 28 Aug 2025 | 0:55 | test of the fifth version | not measured |
| [palawan](https://commons.wikimedia.org/wiki/File:Balikatan_25-_U_S_%2C_Philippines_forces_remodel_learning_center_for_Brooke%E2%80%99s_Point%2C_Palawan%2C_locals_%28959331%29.webm) | U.S. Marine Corps video by Cpl. Simon Saravia | 16 Apr 2025 | 0:57 | test of the fifth version | not measured |
| [santos](https://commons.wikimedia.org/wiki/File:Obra_da_ponte_sobre_o_Rio_S%C3%A3o_Jorge_tem_nova_etapa_conclu%C3%ADda.webm) | Prefeitura de Santos | 23 Jul 2020 | 1:12 | test of the fifth version | not measured |
| [republique](https://commons.wikimedia.org/wiki/File:Place_de_la_R%C3%A9publique_%28Paris%29%2C_r%C3%A9am%C3%A9nagement%2C_2012-06-19_02.ogv) | Coyau | 19 Jun 2012 | 0:50 | test of the fifth version | not measured |
| [kolkata](https://commons.wikimedia.org/wiki/File:Demolition_of_the_House_of_Ram_Prasad_Mitra.webm) | Bong Blogger | 29 Mar 2018 | 0:48 | test of the fifth version | not measured |
| [tampere](https://commons.wikimedia.org/wiki/File:Asemakeskus_4th_of_May_2018.webm) | Mikael Maffei | 4 May 2018 | 1:22 | test of the fifth version | not measured |
| [manila](https://commons.wikimedia.org/wiki/File:Visit_to_the_Construction_Site_of_Metro_Manila_Subway_-_4_November_2023.webm) | Philippine Government - Radio Television Malacañang | 4 Nov 2023 | 0:47 | test of the fifth version | not measured |
| [ljubljana](https://commons.wikimedia.org/wiki/File:Building_site_on_the_Igri%C5%A1ka_and_Erjav%C4%8Deva_street.webm) | Sounds of Changes | 18 Jul 2019 | 1:03 | test of the fifth version | not measured |
| [parisscaffold](https://commons.wikimedia.org/wiki/File:D%C3%A9montage_d%27%C3%A9chafaudage.ogv) | Coyau | 15 Mar 2012 | 10 min | test of the fifth version | not measured |
| [chernobyl](https://commons.wikimedia.org/wiki/File:Radiation_shielding_for_workers_at_the_Chernobyl_New_Safe_Confinement.webm) | Carl Willis | 2015 | 1:27 | test of the fifth version | not measured |
| [nyshed](https://commons.wikimedia.org/wiki/File:Erecting_a_sidewalk_shed_on_Broadway_and_56th_Street.webm) | CmdrDan | 2026 | 0:30 | test of the fifth version | not measured |
| [aanekoski](https://commons.wikimedia.org/wiki/File:Keitelejazz_Volunteer_Work_II-_Lifting_the_Tent_Frame.webm) | Antti Makkonen | 25 Jun 2018 | 2:50 | test of the fifth version | not measured |
| [hongkong](https://commons.wikimedia.org/wiki/File:Workers_dismantling_scaffolding.ogv) | Pleclown | 27 Oct 2012 | 1:19 | test of the fifth version | not measured |
| [nynight](https://commons.wikimedia.org/wiki/File:Using_a_plate_compactor_to_settle_a_countersunk_steel_plate_on_8th_Avenue_and_43rd_Street_in_Manhattan%3DPXL_20261008_012104035.webm) | CmdrDan | 7 Oct 2026 | 0:28 | test of the fifth version | not measured |
| [quezon](https://commons.wikimedia.org/wiki/File:Inspection_of_the_Metro_Manila_Subway_Project_Contract_Package_102_-_Quezon_Avenue_Station_-_23_September_2026.webm) | Philippine Government - Radio Television Malacañang | 23 Sep 2026 | 3:25 | test of the fifth version | not measured |
| [archive](https://commons.wikimedia.org/wiki/File:Felix_Waechter%2C_Presserundgang_Stadtarchiv_K%C3%B6ln%2C_August_2018.webm) | Maximilian Schönherr | 17 Aug 2018 | 4:41 | test of the fifth version | not measured |
| [tram](https://commons.wikimedia.org/wiki/File:Retrait_d%27une_ancienne_canalisation_sur_le_chantier_de_tram.webm) | Touam (Hervé Agnoux) | 3 Aug 2022 | 2:51 | test of the fifth version | not measured |
| [miqua](https://commons.wikimedia.org/wiki/File:Betonage_des_Sporn_f%C3%BCr_das_MiQua.webm) | Raimond Spekking | 18 Oct 2017 | 2:20 | test of the fifth version | not measured |
<!-- /auto -->

Two more films of the London site were measured before the choice (`results/video_choice.csv`). No film was used to choose a score limit of the first two
versions. The limit of the third version was set on films 09, 11, 12, 16, 19 and 20.
