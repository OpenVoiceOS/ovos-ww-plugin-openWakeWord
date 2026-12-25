# Models

<!-- agent-hint
covers: the pretrained models, their license and language, and how the plugin picks a model for a key phrase
source: ovos_ww_plugin_openwakeword/__init__.py, test/unittests/test_multiclass_models.py
generated: no
verify: python3 docs/check_examples.py
see: ../readme.md, configuration.md
-->

This page tells you which pretrained models you can use and how the plugin picks one for your wake
word.

## Pretrained models

openWakeWord publishes the models. Its README says that they support English only.

| You say | Key phrase (the section name) |
|---|---|
| "alexa" | `alexa` |
| "hey mycroft" | `hey_mycroft` |
| "hey jarvis" | `hey_jarvis` |
| "set a 10 minute timer", or a similar phrase for one of six durations | `timer` |

openWakeWord also lists a "hey rhasspy" model and a model for a question about the weather. To see
the file names of the pretrained models, run this command:

```bash
python -c "import openwakeword; print(openwakeword.get_pretrained_model_paths('onnx'))"
```

`timer` is a multi-class model: it gives one score for each of six durations (1, 5, 10, 20 and 30
minutes, and 1 hour). Several phrases match each duration, for example "set an alarm for 10
minutes". The plugin detects the wake word when one of these scores reaches the threshold.

**License:** the pretrained models have the
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. You must not use
them for a commercial purpose.

## How the plugin picks a model

When `models` is not set, the plugin does these steps:

1. It changes the key phrase to lower case and each space to an underscore.
2. It asks openWakeWord to download the first pretrained model whose file name contains that text.
3. It loads each pretrained model of the selected framework whose file name contains that text.

Use the full name of one model as the section name. A name such as `hey` is part of several model
names, but the plugin downloads only the first of them, so the load can fail.

When no file name contains the text, the plugin logs a warning. It then downloads all the pretrained
models, about 12 MB for both formats, and loads all of them. Each of their phrases activates the
wake word. Thus a section name such as `hey_computer` does not give you a "hey computer" wake word.

The first load needs an internet connection for the download.

## Your own wake word

openWakeWord can [train a model](https://github.com/dscripka/openWakeWord#training-new-models) for a
different phrase. Put the model file in [`models`](configuration.md#your-own-model-files).

---

[← Prev](configuration.md) · [Home](index.md) · [Next →](python.md)
