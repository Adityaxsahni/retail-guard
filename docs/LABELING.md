# Labelling guide for own clips

## Labels

| Label | Use it when | Typical segment |
|---|---|---|
| `normal` | Walking, browsing, looking, holding an item openly, putting it in the basket | Whole clip, or the parts around an action |
| `pick` | The hand takes a product off the shelf (it may later go back, to the basket, or be hidden) | From hand reaching the item to the item leaving the shelf, about 1-2 s |
| `conceal` | The item goes into a bag, pocket, under clothing, or is covered so it leaves view | From item moving toward the body/bag until it is out of sight, about 1-3 s |

Rules
1. Label the **action**, not the person's intent. A pick that is put back is still `pick`.
2. One clip can have several segments: e.g. `pick` 1.0-2.2 s, then `conceal` 3.0-4.5 s.
3. Segments must not overlap. Leave a few frames gap if unsure.
4. If no action happens (pure browsing), label the whole clip `normal` (press `n` with no marks).
5. If you cannot tell, skip the clip and write it in `notes` later. Bad labels hurt more than missing ones.
6. Two people label 10 of the same clips each and compare. Report agreement in the final report.

## File: `data/labels/own_clips.csv`

One row per segment.

| Column | Example | Meaning |
|---|---|---|
| clip_id | hide_bag_cam1_top_20261212_004 | file name without extension |
| file | data/own_clips/hide_bag_cam1_top_20261212_004.mp4 | path from repo root |
| label | conceal | normal, pick or conceal |
| start_frame | 75 | first frame of the action |
| end_frame | 140 | last frame of the action (inclusive) |
| fps | 25.0 | to convert frames to seconds |
| scenario | hide_bag | what the clip was staged to show (from the file name) |
| camera | cam1_top | camera position |
| notes | partly occluded by shelf | free text |
| labeled_by | PG | initials |

Example:

```csv
clip_id,file,label,start_frame,end_frame,fps,scenario,camera,notes,labeled_by
hide_bag_cam1_top_20261212_004,data/own_clips/hide_bag_cam1_top_20261212_004.mp4,pick,30,62,25.0,hide_bag,cam1_top,,PG
hide_bag_cam1_top_20261212_004,data/own_clips/hide_bag_cam1_top_20261212_004.mp4,conceal,75,140,25.0,hide_bag,cam1_top,,PG
normal_buy_cam1_top_20261212_001,data/own_clips/normal_buy_cam1_top_20261212_001.mp4,normal,0,249,25.0,normal_buy,cam1_top,,PG
```

## Privacy

- Record only consenting actors; keep a short signed consent note per person.
- Raw clips stay on your machine (`data/own_clips/` is git-ignored). Commit only the CSV.
- No names or faces in labels: people are referred to by clip only.
