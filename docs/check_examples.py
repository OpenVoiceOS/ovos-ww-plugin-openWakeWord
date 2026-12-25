"""Compare the documentation pages with the source. Standard library only."""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "readme.md", *sorted((ROOT / "docs").glob("*.md"))]
# keys that the OVOS listener and factory read from a hotwords section
LISTENER_KEYS = {"module", "active", "listen", "fallback_ww"}

source = (ROOT / "ovos_ww_plugin_openwakeword" / "__init__.py").read_text()
tree = ast.parse(source)
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
texts = {page.relative_to(ROOT).as_posix(): page.read_text() for page in PAGES}
errors = []
compared = []


def check(ok, what):
    compared.append(what)
    if not ok:
        errors.append(what)


def blocks(text, language):
    return re.findall(rf"^```{language}\n(.*?)^```$", text, re.S | re.M)


def rows(text, first_header):
    """First column and second column of the table whose header starts with first_header."""
    found = re.search(rf"^\| {re.escape(first_header)} \|.*\n\|[-|]+\n((?:\|.*\n)+)", text, re.M)
    if not found:
        return {}
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in found.group(1).splitlines()]
    return {row[0].strip("`"): row[1] for row in cells}


# config keys and literal defaults of self.config.get(...)
keys = {}
for node in ast.walk(tree):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get" and ast.unparse(node.func.value) == "self.config"):
        default = node.args[1] if len(node.args) > 1 else None
        keys[node.args[0].value] = default

table = rows(texts["readme.md"], "Key")
check(set(table) == set(keys), f"readme key table {sorted(table)} == code keys {sorted(keys)}")
for key, default in keys.items():
    cell = table.get(key, "")
    if default is None:
        check(cell == "not set", f"{key}: default cell is 'not set', got {cell!r}")
    elif isinstance(default, (ast.Constant, ast.Dict)):
        expected = f"`{ast.literal_eval(default)!r}`"
        check(cell == expected, f"{key}: default {expected}, got {cell!r}")
    else:
        check(cell == "`tflite` or `onnx`", f"{key}: computed default, got {cell!r}")

legacy = next(ast.literal_eval(n.iter) for n in ast.walk(tree)
              if isinstance(n, ast.For) and ast.unparse(n.target) == "legacy_key")
for key in legacy:
    check(f"`{key}`" in texts["readme.md"], f"ignored key {key} is named in readme.md")

# entry point, package name and extras
entry_points = project["entry-points"]["opm.wake_word"]
(module_name, target), = entry_points.items()
for name, text in texts.items():
    for block in blocks(text, "json"):
        try:
            conf = json.loads(block)
        except json.JSONDecodeError as e:
            check(False, f"{name}: JSON block parses ({e})")
            continue
        for word, section in conf["hotwords"].items():
            check(section.get("module") == module_name, f"{name}: module of {word} is {module_name}")
            unknown = set(section) - set(keys) - LISTENER_KEYS
            check(not unknown, f"{name}: unknown keys in {word}: {sorted(unknown)}")
    for command in re.findall(r"^uv pip install (.*)$", "\n".join(blocks(text, "bash")), re.M):
        if "-e " in command:
            continue
        spec = command.split()[-1].strip('"')
        if spec.startswith("openwakeword"):
            check(any(d.startswith(spec + ";") for d in project["dependencies"]),
                  f"{name}: {spec} is the openwakeword range of pyproject.toml")
        else:
            package, _, extra = spec.rstrip("]").partition("[")
            check(package == project["name"], f"{name}: package {package}")
            check(not extra or extra in project["optional-dependencies"], f"{name}: extra {extra}")

# constructor signature, imports and attributes
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
check(target.endswith(":" + cls.name), f"entry point class is {cls.name}")
init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
signature = (f'{cls.name}(key_phrase="{ast.literal_eval(init.args.defaults[0])}", '
             f'config={ast.literal_eval(init.args.defaults[1])})')
check(signature in texts["docs/python.md"], f"docs/python.md has {signature}")
attributes = {n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)
              and isinstance(n.ctx, ast.Store) and ast.unparse(n.value) == "self"}
methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
for attribute in rows(texts["docs/python.md"], "Attribute"):
    check(attribute in attributes, f"attribute {attribute} exists")
for method in rows(texts["docs/python.md"], "Method"):
    check(method.split("(")[0] in methods, f"method {method} exists")
for name, text in texts.items():
    for block in blocks(text, "python"):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module == "ovos_ww_plugin_openwakeword":
                check([a.name for a in node.names] == [cls.name], f"{name}: imports {cls.name}")
chunk = next(n.comparators[0].value for n in ast.walk(tree)
             if isinstance(n, ast.Compare) and ast.unparse(n.left) == "len(self.audio_buffer)")
check(f"{chunk} samples" in texts["docs/python.md"], f"docs/python.md gives {chunk} samples")
check(f"readframes({chunk})" in texts["readme.md"], f"readme example reads {chunk} samples")


# printed outputs and pretrained key phrases, against the unit tests
def test_source(name):
    return (ROOT / "test" / "unittests" / name).read_text()


refire = test_source("test_no_refire_after_detection.py")
multiclass = test_source("test_multiclass_models.py")
check(blocks(texts["readme.md"], "text") == ["1\n"]
      and re.search(r"assertEqual\(\s*1, detections_during_positive", refire) is not None,
      "readme output 1 is the detection count that the test asserts")
clip = re.search(r'wave\.open\("([^"]+)"', texts["readme.md"]).group(1)
check((ROOT / clip).is_file() and Path(clip).name in refire, f"readme clip {clip} is the test clip")
check(blocks(texts["docs/python.md"], "text") == ["6\n"] and "assertEqual(6, len(expected))" in multiclass,
      "docs/python.md output 6 is the timer label count that the test asserts")
# key phrases that the constructor default or a test loads. A test names a phrase that is
# not a pretrained model in mock_download.assert_any_call
loaded = [ast.literal_eval(init.args.defaults[0])]
not_pretrained = set()
for path in (ROOT / "test").rglob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call):
            continue
        if ast.unparse(node.func) == cls.name:
            values = node.args[:1] + [k.value for k in node.keywords if k.arg == "key_phrase"]
            loaded += [v.value for v in values if isinstance(v, ast.Constant)]
        elif ast.unparse(node.func).endswith(".assert_any_call") and node.args:
            not_pretrained.update(ast.literal_eval(node.args[0]))
loaded = {phrase.lower().replace(" ", "_") for phrase in loaded} - not_pretrained
phrases = [cell.strip("`") for cell in rows(texts["docs/models.md"], "You say").values()]
check(bool(phrases), "docs/models.md has the key phrase table")
for phrase in phrases:
    check(phrase in loaded, f"key phrase {phrase} is loaded by the constructor default or a test")

for what in compared:
    print(("FAIL " if what in errors else "ok   ") + what)
print(f"compared: {len(compared)}, failed: {len(errors)}")
sys.exit(1 if errors else 0)
