# From COCO annotations to traffic scene graphs

Each frame becomes a graph of road users. A geometry audit flags boxes for human inspection before the graph is used. This is a standalone example with synthetic annotations. No traffic images were used to train the classifiers in the main study.

## Annotation protocol for a small sample

1. Choose 10–15 diverse Indian road frames you have permission to use. Try a busy junction, a partially obscured pedestrian and a queue of two-wheelers. Avoid near-duplicates. Keep the original images private if sharing rights are unclear. Remove identifying faces and licence plates from any public examples.
2. In CVAT, create classes for pedestrian, rider, two-wheeler, auto-rickshaw, car, bus and truck. Record the source, usage conditions and capture sequence for every frame. These are proposed practice rules. Use the assigned project taxonomy in an actual labelling campaign.
3. Draw tight boxes around the *visible* parts of each object. Label the rider separately from the two-wheeler. Mark an object as occluded when another object hides it and as truncated when the frame cuts through it. Create a custom truncated flag if needed. Add a note for an uncertain class instead of guessing. Log when no object of interest is visible.
4. Export in [COCO format](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/), unzip it and pass the instances JSON to the audit. Check that any attributes you need survived export. Preserve the native annotation export as well.
5. Review every flag plus two randomly chosen unflagged frames. Keep a before/after record for one correction. If possible, independently re-label a few frames and explain disagreements.

Run from the project root with Python 3.

```bash
python traffic/audit.py traffic/example_synthetic.json --out example_audit.json
# Replace the example path with your COCO file
python traffic/audit.py traffic/private/instances_default.json --out audit.json
```

The synthetic check should flag annotation 4 for crossing the image boundary and boxes 1 and 2 for unusually high overlap. High overlap can be valid. The script never removes a potential duplicate automatically.

## What the graph means

Each valid individual box becomes a node with four features (relative bottom-centre x and y, relative width and height). Its class is stored separately. An edge joins each node to up to two nearest bottom centres in pixel space. The graph is symmetrised and the edge endpoints are original COCO annotation IDs. Image-plane proximity is affected by perspective and cannot establish actual distance, collision danger or interaction. Correct flagged annotations and rerun the audit before interpreting counts or edges.

The script checks format, references, boundaries, crowd regions and potential same-class duplicates at IoU of at least 0.90. It cannot find missing pedestrians or incorrect semantic labels. A future model would need many more examples with splits grouped by drive or camera.

## Suggested record of corrections

| Frame | Object | Initial decision | Review evidence | Correction | Rule to retain |
|---|---|---|---|---|---|
| | | | | | |
