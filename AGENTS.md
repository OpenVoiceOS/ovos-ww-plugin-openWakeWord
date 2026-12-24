# AGENTS.md

OpenVoiceOS wake word plugin that runs openWakeWord models. It registers
`ovos-ww-plugin-openwakeword` in the `opm.wake_word` entry point group.

## Map

| Path | Content |
|---|---|
| `ovos_ww_plugin_openwakeword/__init__.py` | All the plugin code: `OwwHotwordPlugin` |
| `ovos_ww_plugin_openwakeword/version.py` | Version block that the release workflow writes |
| `test/unittests/` | Unit tests |
| `test/test_e2e_listener.py` | Listener test with `ovoscope`, only with a TFLite runtime |
| `test/data/`, `test/fixtures/` | WAV clips for the tests |
| `docs/` | User documentation and `check_examples.py` |
| `readme.md` | Package readme. `pyproject.toml` names this file in lower case |
| `.github/workflows/` | CI and release. All but `conventional-label.yml` call workflows of `OpenVoiceOS/gh-automations` |

## Setup and test

The install and test commands follow `.github/workflows/build_tests.yml`. No workflow runs
`docs/check_examples.py`, so run it after each change of the docs or the config keys. The tests
download openWakeWord models, so they need an internet connection.

```bash
uv venv
uv pip install --python .venv/bin/python --no-deps "openwakeword>=0.5.0,<1"
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test,onnx]"
.venv/bin/pytest test
python3 docs/check_examples.py
```

`check_examples.py` compares the tables and code blocks of the pages with the source. The repository
has no lint workflow.

## Rules that tests enforce

- The `ImportError` for a missing `openwakeword` names `tflite-runtime` and both install commands.
- The default framework is `onnx` without a TFLite runtime, and `tflite` with one.
- The download gets only the key phrase, in lower case and with underscores.
- An unknown key phrase downloads and loads the full pretrained set.
- With `models` set, the plugin does not call `download_models`.
- The plugin picks a pretrained model by its file name, not by its full path.

Detection and configuration:

- `timer` has six labels, and the background class is not one of them.
- One spoken wake word gives one detection. Do not write zeros into openWakeWord buffers.
- The `model` and `sensitivity` keys give a warning.

## Workflows

- `release_workflow.yml` publishes an alpha when a pull request merges into `dev`.
- `publish_stable.yml` publishes a stable release from `master`.
- Do not edit `version.py` by hand.
- `conventional-label.yml` labels a pull request from its conventional commit title.
- `license_check.yml` checks the licenses of the dependencies.
