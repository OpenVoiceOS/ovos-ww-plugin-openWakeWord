# openWakeWord plugin for OpenVoiceOS

<!-- agent-hint
covers: what the plugin does, how to install it, the mycroft.conf block, the config keys and a Python example
source: ovos_ww_plugin_openwakeword/__init__.py, pyproject.toml, test/unittests/test_no_refire_after_detection.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) wake word plugin runs
[openWakeWord](https://github.com/dscripka/openWakeWord) models. The OVOS listener uses it to
detect the phrase that starts a command. openWakeWord trains its pretrained models on synthetic
speech.

## Install

Install the plugin in the environment that runs OpenVoiceOS:

```bash
uv pip install --prerelease=allow ovos-ww-plugin-openwakeword
```

The `--prerelease=allow` flag is necessary because the correct scoring of multi-class models, such
as `timer`, is in prereleases only.

With Python 3.12 and newer, use these two commands instead:

```bash
uv pip install --no-deps "openwakeword>=0.5.0,<1"
uv pip install --prerelease=allow "ovos-ww-plugin-openwakeword[onnx]"
```

On Linux, `openwakeword` requires `tflite-runtime`, which has no package for these Python
versions. For this reason the plugin does not declare `openwakeword` as a dependency for them. The
`onnx` extra installs the packages that ONNX inference needs.

With Python before 3.12, the plugin requires `numpy<2`.

## Configuration

Add this to `~/.config/mycroft/mycroft.conf`, then restart the listener:

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-openwakeword"
    }
  }
}
```

The section name is the key phrase. The plugin loads the pretrained model with that name.

**Caution:** when no pretrained model file name contains the key phrase, the plugin loads all the
pretrained models. Then each of their phrases activates the wake word. To use a different phrase,
set `models`.

| Key | Default | Effect |
|---|---|---|
| `models` | not set | A list of model file paths. The plugin loads these files and downloads nothing. See [your own model files](docs/configuration.md#your-own-model-files). |
| `inference_framework` | `tflite` or `onnx` | The format of the model files. The default is `tflite` when a TFLite runtime imports, and `onnx` when it does not. |
| `threshold` | `0.5` | The plugin detects the wake word when a model score is this value or more. |
| `custom_verifier_models` | `{}` | A map from a model name to a custom verifier model file. |
| `custom_verifier_threshold` | `0.1` | The plugin gives this value to openWakeWord for the verifier models. |

The plugin ignores the `model` and `sensitivity` keys and logs a warning for each one.

## Example

This example reads a test clip, so run it from the root of a clone of this repository:

```python
import wave

from ovos_ww_plugin_openwakeword import OwwHotwordPlugin

plugin = OwwHotwordPlugin("alexa", {"threshold": 0.5})
detections = 0
with wave.open("test/data/alexa_16k.wav", "rb") as clip:
    while chunk := clip.readframes(1280):
        plugin.update(chunk)
        detections += plugin.found_wake_word()
print(detections)
```

```text
1
```

The first load downloads the `alexa` model, so it needs an internet connection.

## Documentation

| Page | What you get there |
|---|---|
| [Configuration](docs/configuration.md) | More wake words, the inference framework, your own models and verifiers. |
| [Models](docs/models.md) | The pretrained models, their license, and how the plugin picks one. |
| [Use from Python](docs/python.md) | The class, its methods and its attributes. |
| [Wake word plugins, OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/wake-word-plugins/) | The wake word settings of the listener and the other engines. |

## Credits

[dscripka](https://github.com/dscripka) makes [openWakeWord](https://github.com/dscripka/openWakeWord),
the engine that this plugin runs. The package metadata names dscripka as the author.
[OVOS Plugin Manager](https://github.com/OpenVoiceOS/ovos-plugin-manager) loads the plugin.

## License

The plugin has the [Apache-2.0](LICENSE) license. The pretrained openWakeWord models have the
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license, which does not
permit commercial use.
