# BGT9 — Which class slot of an RF-DETR file has which name

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-30 (accepted on 2026-12-30: the code of upstream gives the rule).

## Decision

1. **Class names of a platform model.** A file of the Roboflow platform records no class names. Its first class slot
   is the background, and the classes come after it. The plugin takes the names from the dataset version. When that
   list is empty, it takes the names of the project in alphabetical order. The user must check the names.
2. **Class names of a local run.** `rfdetr` 1.6 and newer records one name for each slot. A file of `rfdetr` 1.5 or older
   with `dataset_file` `roboflow` has no class in its first slot. Only these older versions saved the arguments as a
   namespace.
3. **Names that are not valid.** An empty name is a slot with no class. When two slots have the same name, or no slot has a
   name, the plugin asks the user before the conversion.

## Reason

- Item 1: the Roboflow package puts a background name before the class names of an RF-DETR model
  ([`model_processor.py`](https://github.com/roboflow/roboflow-python/blob/9edc22c043f9f85e7b3b2cae943a5772d43d1399/roboflow/util/model_processor.py#L995-L996)),
  and the Roboflow server removes it again
  ([`rfdetr.py`](https://github.com/roboflow/inference/blob/67ecf76b0629f3b26db05b0ef0b2f66933c2c6e7/inference/models/rfdetr/rfdetr.py#L602-L610)).
  With no empty first slot, each label is wrong by one class. The classes of a project can change after the training,
  so only the user can confirm them.
- Item 2: a Roboflow export in the COCO format starts with a group category. Before version 1.10, `rfdetr` gave slot 0 to
  it. Up to version 1.5, `rfdetr` did not record its name, and added 1 to the index of each name
  ([`detr.py`](https://github.com/roboflow/rf-detr/blob/4817470bb00d335302d342df8d6570fffd549bcf/src/rfdetr/detr.py#L308)).
  The head has one slot more than the names in both cases, so the number of slots does not show the difference.
- Item 3: skellytracker refuses such a sidecar, but only after the conversion.

## Limits

- The class list of the dataset version was empty in the two real runs of 2026-12-30. The model has four classes. On pictures of its
  dataset, its most frequent slot agreed with item 1. No other platform model was tested.
- Item 2 comes from the code of `rfdetr`. No file of an older version was tested. A COCO dataset with no group category
  gives wrong names with version 1.5: that version adds 1 also then. When the training of version 1.6 to 1.9 got its
  class names by hand, without the group category, each name is also wrong by one slot.

## Open work

See [open-work.md](../open-work.md).
