# Use from Python

<!-- agent-hint
covers: the OwwHotwordPlugin class, its constructor, methods and attributes
source: ovos_ww_plugin_openwakeword/__init__.py, test/unittests/test_multiclass_models.py
generated: no
verify: python3 docs/check_examples.py
see: ../readme.md, models.md
-->

This page is for a program that feeds audio to the plugin without the OVOS listener. The
[README](../readme.md#example) has a full example that reads a WAV file.

## Create the plugin

```python
from ovos_ww_plugin_openwakeword import OwwHotwordPlugin

plugin = OwwHotwordPlugin("timer", {"threshold": 0.5})
print(len(plugin.model_labels[plugin.model_names[0]]))
```

```text
6
```

The signature is `OwwHotwordPlugin(key_phrase="hey jarvis", config=None)`. The `config` argument
takes the keys of one `hotwords` section. When `config` is `None` or empty, the plugin reads the
section `hotwords.<key_phrase>` from the OpenVoiceOS configuration.

## Feed audio

| Method | What it does |
|---|---|
| `update(chunk)` | Takes `bytes` of 16-bit, 16 kHz, mono PCM audio. |
| `found_wake_word()` | Returns `True` one time after a detection, and `False` in all other cases. |

`update` collects audio until it has 1280 samples or more, which is 80 ms or more. It then sends
all of that audio to openWakeWord. openWakeWord scores each full block of 1280 samples and keeps the
remainder for the next call. For more than one block, it returns the highest score.

After a detection, the plugin resets the state of openWakeWord.

## Attributes

| Attribute | Content |
|---|---|
| `inference_framework` | `tflite` or `onnx`, the framework that the plugin asks openWakeWord to use. |
| `model_names` | The names of the loaded models. |
| `model_labels` | For each model name, the score labels that the plugin reads. |

---

[← Prev](models.md) · [Home](index.md)
