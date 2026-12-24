# Configuration

<!-- agent-hint
covers: how the listener loads the plugin, the inference framework, the threshold, own model files and verifier models
source: ovos_ww_plugin_openwakeword/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: ../readme.md, models.md
-->

This page tells you how the OVOS listener loads the plugin and what the settings change. The
[README](../readme.md#configuration) has the table of keys.

## Select the wake words

Each wake word has its own section under `hotwords` in `mycroft.conf`. The section name is the key
phrase, and `module` is `ovos-ww-plugin-openwakeword`.

The listener loads the section that `listener.wake_word` names, unless that section has
`"active": false`. For one more wake word, set `active` and `listen` in its section:

```json
{
  "hotwords": {
    "alexa": {
      "module": "ovos-ww-plugin-openwakeword",
      "active": true,
      "listen": true
    }
  }
}
```

## The `hey_mycroft` section

The default configuration of OpenVoiceOS has a `hey_mycroft` section for a different engine. Your
section merges with that section, so keys such as `model` and `sensitivity` stay in it. The plugin
ignores these two keys and logs a warning for each one.

A `fallback_ww` key also stays. When the plugin fails to load, OVOS loads the wake word that this
key names.

## Inference framework

openWakeWord runs TFLite models (`.tflite`) and ONNX models (`.onnx`). The
`inference_framework` key selects one of the two.

- The default is `tflite` when `tflite_runtime` or `tensorflow.lite` imports.
- In all other cases the default is `onnx`.
- When you set `tflite` and neither `tflite_runtime` nor `tensorflow.lite` imports, the plugin logs a
  warning and uses `onnx`.

openWakeWord runs TFLite models with `tflite_runtime` only. With `tensorflow.lite` alone,
openWakeWord uses ONNX. For your own models, give `.onnx` files and set `inference_framework` to
`onnx`.

## Threshold

openWakeWord gives each model a score. The plugin detects the wake word when the score is
`threshold` or more. The default is `0.5`.

- Increase the value when the assistant wakes on other speech.
- Decrease the value when the assistant does not hear the phrase.

The one value applies to all the models of the section.

## Your own model files

Set `models` to use model files that you trained or downloaded. Give full paths, because the plugin
gives each path to openWakeWord as it is. Each model in the list activates the wake word.

```json
{
  "listener": {
    "wake_word": "my_word"
  },
  "hotwords": {
    "my_word": {
      "module": "ovos-ww-plugin-openwakeword",
      "models": ["/home/ovos/models/my_word.onnx"],
      "inference_framework": "onnx"
    }
  }
}
```

Set `inference_framework` to the format of your files. Without `tflite_runtime`, use `.onnx` files.

The plugin downloads nothing when `models` is set. openWakeWord 0.6.0 packages no model files. Its
README shows a `download_models()` call before it loads a model from a path. Run this command one
time in the environment that runs OpenVoiceOS:

```bash
python -c "from openwakeword.utils import download_models; download_models()"
```

Do not put a multi-class model, such as the pretrained `timer` file, in `models`. For that file,
openWakeWord gives generic class labels, and they include the background class. The plugin then
reads the score of every class. To use `timer`, give the section the name `timer` and do not set
`models`.

## Custom verifier models

A custom verifier model is a second filter that openWakeWord trains on the voices of specific
speakers. See the openWakeWord page about
[custom verifier models](https://github.com/dscripka/openWakeWord/blob/main/docs/custom_verifier_models.md).

The keys of `custom_verifier_models` are model names. A model name is the model file name without
its extension, for example `hey_mycroft_v0.1` for a pretrained model.

```json
{
  "hotwords": {
    "hey_mycroft": {
      "module": "ovos-ww-plugin-openwakeword",
      "custom_verifier_models": {
        "hey_mycroft_v0.1": "/home/ovos/models/hey_mycroft_verifier.pkl"
      },
      "custom_verifier_threshold": 0.1
    }
  }
}
```

---

[Home](index.md) · [Next →](models.md)
