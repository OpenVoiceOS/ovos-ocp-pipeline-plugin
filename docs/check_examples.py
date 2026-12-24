"""Compare the tables and lists of README.md and docs/ with the source files.

It reads the sources as text or as an AST. It does not import the package.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ocp_pipeline"
LOCALE = PKG / "locale"
# ovos-bus-client reads these topics, so no source here shows them
CLIENT_TOPICS = {"ovos.common_play.query.response", "ovos.common_play.skill.search_start",
                 "ovos.common_play.skill.search_end"}
# sent through the ovos-bus-client API classes, or a reply to a request
CLIENT_SENT = {"ovos.common_play." + t for t in (
    "query", "query.<skill_id>", "play", "search.populate", "stop", "next",
    "previous", "pause", "resume")} | {"mycroft.audio.service." + t for t in (
    "play", "queue", "stop", "next", "prev", "pause", "resume")}

errors = []


def check(name, found, wanted):
    if found != wanted:
        errors.append(f"{name}: docs {found!r} != source {wanted!r}")
    print(f"compared {name}: {len(wanted) if isinstance(wanted, (list, dict)) else wanted}")


def read(path):
    return (ROOT / path).read_text("utf-8")


def rows(path, header):
    """The cells of each row of the table in ``path`` whose first header is ``header``."""
    lines = read(path).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {header} |"))
    out = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip("|").split("|")])
    return out


def plain(cell):
    return cell.strip("`")


OPM = ast.parse(read("ocp_pipeline/opm.py"))
PROJECT = tomllib.loads(read("pyproject.toml"))["project"]

# stage IDs from the entry points
ids = list(PROJECT["entry-points"]["opm.pipeline"])
main = next(i for i in ids if not i.endswith("-legacy"))
stages = {f"{main}-{t}": f"match_{t}" for t in ("high", "medium", "low")}
stages.update({i: "match" for i in ids if i != main})
check("stage table", {plain(r[0]): plain(r[1]) for r in rows("docs/matching.md", "Stage ID")}, stages)

# intents of the high stage, and one en-US template for each
matcher = next(n for n in OPM.body if isinstance(n, ast.ClassDef) and n.name == "OCPPipelineMatcher")
intents = next(ast.literal_eval(n.value) for n in matcher.body
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "intents")
intents = [i.removesuffix(".intent") for i in intents]
intent_rows = rows("docs/matching.md", "Intent")
check("intent table", sorted(plain(r[0]) for r in intent_rows), sorted(intents))
for r in intent_rows:
    lines = {" ".join(x.split()) for x in read(f"ocp_pipeline/locale/en-US/{plain(r[0])}.intent").splitlines()}
    if plain(r[1]) not in lines:
        errors.append(f"sentence {r[1]} is not in en-US/{plain(r[0])}.intent")

# match examples come from the test files
examples = rows("docs/matching.md", "Language")
for lang, utterance, _, result, query, test in examples:
    text = read(plain(test))
    for value in filter(None, (lang, utterance, query)):
        if value not in text:
            errors.append(f"example {value!r} is not in {plain(test)}")
    # a request that must not match is in a list of the test file
    refused = {c.value for n in ast.parse(text).body if isinstance(n, ast.Assign)
               for items in ast.walk(n.value) if isinstance(items, ast.List)
               for c in items.elts if isinstance(c, ast.Constant)}
    wanted = "no match" if utterance in refused else "match"
    if result != wanted:
        errors.append(f"example {utterance!r}: docs {result!r} != {plain(test)} {wanted!r}")
print(f"compared match examples: {len(examples)} (language, utterance, query and result; not the stage)")
known = {(r[0], r[1], r[2]) for r in examples}
for lang, said, stage, result in rows("README.md", "Language"):
    if (lang, said, stage) not in known:
        errors.append(f"README example {said!r} differs from docs/matching.md")
    query = re.search(r'"(.*)"', result)
    if query and not any(r[1] == said and r[4] == query.group(1) for r in examples):
        errors.append(f"README search text of {said!r} differs from docs/matching.md")

# languages
for language, folder, playback, dialogs, put in rows("docs/languages.md", "Language"):
    d = LOCALE / plain(folder)
    if folder == "not supported":
        d = LOCALE / language
        if d.exists():
            errors.append(f"{language} is shipped, but listed as not supported")
    n = sum((d / f"{i}.intent").is_file() for i in intents)
    support = "no"
    if (d / "put.voc").is_file():
        support = 'yes, with "put to play"' if (d / "put_to_play.voc").is_file() else "yes"
    check(f"language {language}", (int(playback), int(dialogs), put),
          (n, len(list(d.glob("*.dialog"))), support))
listed = {plain(r[1]) for r in rows("docs/languages.md", "Language")} - {"not supported"}
check("locale folders", sorted(listed), sorted(p.name for p in LOCALE.iterdir() if p.is_dir()))


def fmt(node):
    """The default of a ``config.get`` call as the docs write it."""
    try:
        value = ast.literal_eval(node) if node else None
    except ValueError:
        value = None
    return {None: "unset", True: "true", False: "false"}.get(value, str(value)) \
        if not isinstance(value, list) else json.dumps(value)


# keys that the plugin block gives to opm.py
keys = {}
for n in ast.walk(OPM):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" \
            and ast.unparse(n.func.value) == "self.config":
        keys[n.args[0].value] = fmt(n.args[1] if len(n.args) > 1 else None)
documented = {}
for section in ("## Plugin block", "## Legacy stage block"):
    body = read("docs/configuration.md").split(section)[1].split("\n## ")[0]
    for k, default in re.findall(r"^\| `(\w+)` \| (`[^`]*`|unset) \|", body, re.M):
        documented[k] = plain(default)
check("plugin keys and defaults", documented, keys)
for k, default, _ in rows("README.md", "Key"):
    check(f"README key {plain(k)}", plain(default), keys.get(plain(k)))

# classifier keys that the wrapper names
doc = ast.get_docstring(next(n for n in ast.parse(read("ocp_pipeline/context_classify.py")).body
                             if isinstance(n, ast.ClassDef) and n.name == "ContextAwareClassifier"))
named = set(re.findall(r"``(media_classifier_\w+)``", doc))
table = set(re.findall(r"^\| `(media_classifier_\w+)` \|", read("docs/configuration.md"), re.M))
check("classifier keys", sorted(table), sorted(named))

# numbers of the search page
constants = {n.targets[0].id: n.value.value for n in OPM.body
             if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
search = read("docs/search.md")
for name, sentence in (("SHORT_PHRASE_PENALTY", "loses {} points"),
                       ("MAX_PROVIDER_RESULTS", "the first {} results"),
                       ("UNDECLARED_PROVIDER_MAX_CONFIDENCE", "confidence at `{}`")):
    if sentence.format(constants[name]) not in search:
        errors.append(f"docs/search.md does not give {name} = {constants[name]}")
    print(f"compared {name}: {constants[name]}")

# bus topics
read_topics, sent = set(), set()
for source in ("ocp_pipeline/opm.py", "ocp_pipeline/legacy.py"):
    for n in ast.walk(ast.parse(read(source))):
        if not (isinstance(n, ast.Call) and n.args):
            continue
        func = ast.unparse(n.func)
        arg = n.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            topic = arg.value
        elif isinstance(arg, ast.JoinedStr):
            topic = "".join(v.value if isinstance(v, ast.Constant) else f"<{ast.unparse(v.value)}>"
                            for v in arg.values)
        else:
            continue
        if not topic or topic.startswith("ocp:"):
            continue
        if func in ("self.add_event", "self.bus.on"):
            read_topics.add(topic)
        elif func == "Message" or func.endswith((".forward", ".reply")):
            sent.add(topic)
check("topics read", sorted({plain(r[0]) for r in rows("docs/bus-messages.md", "Topic")}),
      sorted(read_topics | CLIENT_TOPICS))
sent_doc = read("docs/bus-messages.md").split("## Topics that the plugin sends")[1]
check("topics sent", sorted(re.findall(r"^\| `([^`]+)` \|", sent_doc, re.M)), sorted(sent | CLIENT_SENT))

# providers extra
extra = sorted(re.split(r"[<>=;]", p)[0].strip() for p in PROJECT["optional-dependencies"]["providers"])
check("providers extra", sorted(plain(r[0]) for r in rows("docs/media-providers.md", "Package in the `providers` extra")), extra)

print("\n".join(errors) if errors else "OK")
sys.exit(1 if errors else 0)
