# FP16 Conversion Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `onnx_convert/fp16.py`.

## Conversion

- The input is the published fp32 artifact. Do not convert from `build/raw`.
- Use `convert_float_to_float16(..., keep_io_types=True)`.
- Return the conversion settings (`FP16_CONVERSION_PARAMS`) and the repair counts as plain data.
  The model report records them. This module must not import report code.
- Keep graph inputs and outputs as float32.
- Keep the output names `dets` and `labels`.
- Do not add preprocessing initializers.
- Save the artifact with the atomic writer.

## Graph repairs

The converter can produce an invalid graph.
Run the repair steps after conversion:

1. Repair output consumers.
2. Repair input consumers.
3. Align Cast output types.
4. Sort the graph nodes.

### Output consumers

`keep_io_types=True` can keep a float32 graph output that another node also uses.
The converter can then give the consumer a float32 input while it declares a float16 output.
`_repair_output_consumers` rewires the consumer to the float16 alias.

### Input consumers

A raw RF-DETR graph can contain an identity `Cast(input -> float32)` before the patch-embedding `Conv`.
The converter adds a float16 input cast.
Its cleanup pass can then remove the float16-to-float32 cast pair.
The `Conv` is rewired to the retained float32 input and keeps float16 weights.
Shape inference then fails with:

```text
W has inconsistent type tensor(float16)
```

`_repair_input_consumers` adds a new float16 `Cast` for each direct consumer of a retained float32 graph input.
It does this only when the consumer declares float16 outputs.

## Validation

Run this check after every conversion:

```python
onnx.checker.check_model(model, full_check=True)
```

Do not skip the full check.
Do not weaken `_assert_float32_io`.

## Tests

Run `tests/test_onnx_convert.py` after a conversion or repair change.
Keep a regression test for every repair step.
Use a graph shape that can trigger the repair.
