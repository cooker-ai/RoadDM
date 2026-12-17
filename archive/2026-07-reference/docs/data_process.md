# Data Preparation

The manuscript uses public source pools covering seven quantitative categories.

| Category | Example source pools listed in the paper |
|:---|:---|
| Pavement pothole | Cracks and Potholes in Road, UDTIRI, Pothole Detection Dataset |
| Pavement crack | S2T-Crack, CFD |
| Stones | MarsData-V2, Stone Dataset |
| Traffic cones | TraCon, Traffic Cone Image Dataset |
| Traffic accident | Accidents Detection Dataset |
| Thrown objects | VOC, COCO, Open Images candidate pools |
| Fog | DENSE |

General-purpose pools require highway-specific filtering and manual verification.
Those exact filtered subsets are not supplied by the manuscript.

## Recommended layout

```text
data/
|-- images/{train,val,test}/
|-- masks/{train,val,test}/
|-- manifests/
|    |-- train.jsonl
|    |-- val.jsonl
|    |-- test.jsonl
```

JSONL record:

```json
{
  "image": "data/images/train/000001.jpg",
  "mask": "data/masks/train/000001.png",
  "request": "a shallow alligator-cracked pothole",
  "prompt": "a shallow alligator-cracked pothole on an asphalt lane, 512x512, pavement pothole, highway photo",
  "category": "pavement_pothole",
  "class_id": 0,
  "resolution": 512
}
```

## Leakage control

- Split by source sequence/site before filtering.
- Keep the real test split fixed across all synthetic-data comparisons.
- Record source dataset, filtering decision, prompt, seed, model branch, and
  sampling steps for every generated sample.
- Do not use test images as decoder supervision or prompt exemplars.
