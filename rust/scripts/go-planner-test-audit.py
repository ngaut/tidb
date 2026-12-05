#!/usr/bin/env python3
# Copyright 2026 PingCAP, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Audit Rust TiDB optimizer test parity against Go TiDB master.

Usage:
    python3 -I rust/scripts/go-planner-test-audit.py <go-master-tree> [--check | --update | --list]

Checks four parity dimensions between `<go-master-tree>` (Go `pingcap/tidb`
master) and `rust/`:
  1. Non-`TestMain` `func Test*` functions under `pkg/planner/**`.
  2. Golden `pkg/planner/**/testdata/*_out.json` files, named suites, and cases.
  3. `tests/integrationtest/t/planner/**/*.test` + optimizer-adjacent topics
     enrolled in `rust/difftests/result-tests/src/enrolled_topics.rs`.
  4. `func Benchmark*` functions under `pkg/planner/**`.

Explicit non-live dispositions (for example dead Cascades v1 `pkg/planner/memo`
and `pkg/planner/implementation`, and Go `go generate` AST generators) live in
`rust/scripts/go-planner-test-audit.dispositions.json`. Any `DEAD_*` disposition
is verified against `<go-master-tree>/pkg/` to ensure zero live non-test callers
outside `pkg/planner/cascades/old/`.

`--check` fails if any unported count exceeds `go-planner-test-audit.baseline`
(monotonic ratchet). `--update` writes the current counts to the baseline.
"""

import collections
import json
import os
import re
import sys
from pathlib import Path

RUST_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = RUST_ROOT / "scripts"
BASELINE_PATH = SCRIPTS_DIR / "go-planner-test-audit.baseline"
DISPOSITIONS_PATH = SCRIPTS_DIR / "go-planner-test-audit.dispositions.json"

GO_TEST_FUNC_RE = re.compile(r"^func\s+(Test\w+)\s*\(", re.MULTILINE)
GO_BENCH_FUNC_RE = re.compile(r"^func\s+(Benchmark\w+)\s*\(", re.MULTILINE)
RUST_TEST_ATTR_RE = re.compile(r"#\[(?:tokio::)?test(?:\([^\]]*\))?\]")
RUST_FN_RE = re.compile(r"(?:pub\s+)?(?:async\s+)?fn\s+([a-zA-Z0-9_]+)\s*\(")
RUST_GO_NAME_RE = re.compile(r"\b(Test[A-Z][A-Za-z0-9_]*|Benchmark[A-Z][A-Za-z0-9_]*)\b")
JSON_COMMENT_RE = re.compile(r"(?sm)^\s*//.*?\n")

PLANNER_RELATED_CRATES = (
    "tidb-planner",
    "tidb-funcdep",
    "tidb-fixcontrol",
    "tidb-resolve",
    "tidb-session",
    "tidb-server",
    "tidb-executor",
    "tidb-bindinfo",
    "tidb-hint",
    "tidb-plancodec",
    "tidb-ranger",
    "tidb-expr",
    "tidb-mview",
    "tidb-mvservice",
    "tidb-stats",
    "difftests",
)

GENERIC_TEST_NAMES = {
    "TestBasic",
    "TestSimple",
    "TestJoin",
    "TestLimit",
    "TestSort",
    "TestUnion",
    "TestCTE",
    "TestIssue",
    "TestWindow",
    "TestPartition",
    "TestSubquery",
    "TestExplain",
    "TestPointGet",
    "TestPrepare",
    "TestIndex",
    "TestStats",
    "TestHint",
    "TestRange",
    "TestSchema",
    "TestView",
    "TestCopy",
    "TestClone",
    "TestEqual",
    "TestHash",
    "TestString",
    "TestFormat",
    "TestParse",
    "TestCheck",
    "TestBuild",
    "TestGet",
    "TestSet",
    "TestNew",
    "TestCache",
    "TestLRU",
    "TestMemoryUsage",
    "TestDelete",
    "TestUpdate",
    "TestInsert",
}

ADJACENT_INTEG_TOPICS = (
    "explain_generate_column_substitute",
    "index_merge",
)


def camel_to_snake(name):
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()


def load_dispositions():
    if not DISPOSITIONS_PATH.exists():
        return {}
    data = json.loads(DISPOSITIONS_PATH.read_text(encoding="utf-8"))
    return data.get("packages", {})


def verify_dead_dispositions(go_root, dispositions):
    errors = []
    pkg_dir = go_root / "pkg"
    for pkg, meta in sorted(dispositions.items()):
        if not meta.get("kind", "").startswith("DEAD_"):
            continue
        import_path = '"github.com/pingcap/tidb/{}"'.format(pkg)
        allowed_prefixes = tuple(meta.get("allowed_caller_prefixes", []))
        for go_file in pkg_dir.rglob("*.go"):
            if go_file.name.endswith("_test.go"):
                continue
            rel = str(go_file.relative_to(go_root))
            if rel.startswith(pkg + "/") or any(rel.startswith(p) for p in allowed_prefixes):
                continue
            text = go_file.read_text(encoding="utf-8", errors="replace")
            if import_path in text:
                errors.append(
                    "disposition {} for {} invalidated by live import in {}".format(
                        meta["kind"], pkg, rel
                    )
                )
    return errors


def index_rust_workspace():
    go_mentions = collections.defaultdict(list)
    rust_test_fns = collections.defaultdict(list)
    rust_bench_mentions = collections.defaultdict(list)
    rust_texts = {}

    for rs_path in sorted(RUST_ROOT.rglob("*.rs")):
        rel = str(rs_path.relative_to(RUST_ROOT))
        if rel.startswith("target/") or rel.startswith("third_party/"):
            continue
        text = rs_path.read_text(encoding="utf-8", errors="replace")
        rust_texts[rel] = text

        is_bench_file = "/benches/" in rel
        for match in set(RUST_GO_NAME_RE.findall(text)):
            if match.startswith("Benchmark"):
                if is_bench_file or "#[bench]" in text or "criterion" in text:
                    rust_bench_mentions[match].append(rel)
            else:
                go_mentions[match].append(rel)

        lines = text.splitlines()
        in_test_attr = False
        for line in lines:
            stripped = line.strip()
            if RUST_TEST_ATTR_RE.search(stripped):
                in_test_attr = True
            elif in_test_attr:
                fm = RUST_FN_RE.search(stripped)
                if fm:
                    rust_test_fns[fm.group(1)].append(rel)
                    in_test_attr = False
                elif stripped and not stripped.startswith(("#[", "//")):
                    if stripped.startswith(("struct ", "enum ", "impl ", "mod ", "use ", "const ", "static ")):
                        in_test_attr = False

    return go_mentions, rust_test_fns, rust_bench_mentions, rust_texts


def test_is_matched_in_rust(go_test, go_mentions, rust_test_fns, rust_texts):
    snake_full = camel_to_snake(go_test)
    snake_strip = camel_to_snake(go_test[4:]) if go_test.startswith("Test") else snake_full

    hits = []
    for rel in go_mentions.get(go_test, []):
        hits.append(("cite", rel))
    for rel in rust_test_fns.get(snake_full, []):
        hits.append(("fn_full", rel))
    for rel in rust_test_fns.get(snake_strip, []):
        hits.append(("fn_strip", rel))

    test_hits = []
    for kind, rel in hits:
        parts = Path(rel).parts
        crate = parts[1] if len(parts) >= 2 and parts[0] == "crates" else parts[0]
        if not any(crate.startswith(p) for p in PLANNER_RELATED_CRATES):
            continue
        text = rust_texts[rel]
        is_test_file = (
            ("/tests/" in rel)
            or rel.endswith("_test.rs")
            or rel.endswith("_source.rs")
            or (
                (
                    Path(rel).name.startswith("tests_")
                    or rel.endswith("/tests.rs")
                    or rel.endswith("_tests.rs")
                )
                and bool(RUST_TEST_ATTR_RE.search(text))
            )
        )
        if kind in ("fn_full", "fn_strip"):
            in_test_mod = True
            neg = False
        else:
            lines = text.splitlines()
            cfg_line = None
            for idx, l in enumerate(lines):
                if "#[cfg(test)]" in l:
                    cfg_line = idx
                    break
            in_test_mod = False
            neg = False
            for idx, l in enumerate(lines):
                if go_test in l:
                    if cfg_line is not None and idx >= cfg_line:
                        in_test_mod = True
                    low = l.lower()
                    if any(w in low for w in ("not ported", "unported", "cannot be ported", "deferred")):
                        neg = True
        if (is_test_file or in_test_mod) and not neg:
            test_hits.append((kind, crate, rel))

    if go_test in GENERIC_TEST_NAMES and test_hits:
        test_hits = [
            h
            for h in test_hits
            if h[1].startswith(("tidb-planner", "tidb-funcdep", "tidb-fixcontrol", "tidb-resolve"))
            or h[0] == "cite"
        ]
    return bool(test_hits)


def audit_golden_jsons(go_root, rust_texts):
    total_files = 0
    loaded_files = 0
    total_suites = 0
    covered_suites = 0
    total_cases = 0
    covered_cases = 0
    unloaded = []

    loader_tokens = ("include_str!", "read_to_string", "File::open", "load_suite", "from_strs", "load_planner_suite")
    for out_json in sorted((go_root / "pkg" / "planner").rglob("*_out.json")):
        total_files += 1
        rel = str(out_json.relative_to(go_root))
        rel_after_planner = str(out_json.relative_to(go_root / "pkg" / "planner"))
        suite_stem = out_json.name[: -len("_out.json")]
        rel_dir = str(out_json.parent.relative_to(go_root))
        rel_dir_after_planner = str(out_json.parent.relative_to(go_root / "pkg" / "planner"))

        raw = JSON_COMMENT_RE.sub("", out_json.read_text(encoding="utf-8"))
        data = json.loads(raw)
        suites = []
        for item in data:
            name = item.get("Name") or item.get("name") or ""
            cases = item.get("Cases") or item.get("cases") or []
            suites.append((name, len(cases) if isinstance(cases, list) else 1))
        total_suites += len(suites)
        total_cases += sum(c for _, c in suites)

        loaders = []
        for rpath, rtext in rust_texts.items():
            if not any(tok in rtext for tok in loader_tokens):
                continue
            # Direct path match (either pkg/planner/... or go_master_planner_testdata/...)
            # OR TestData::load_suite(dir, suite_stem, ...)
            if rel in rtext or ("go_master_planner_testdata/" + rel_after_planner) in rtext:
                loaders.append(rpath)
            elif (
                (rel_dir in rtext or ("go_master_planner_testdata/" + rel_dir_after_planner) in rtext)
                and ('"{}"'.format(suite_stem) in rtext)
            ):
                loaders.append(rpath)

        if loaders:
            loaded_files += 1
        else:
            unloaded.append((rel, len(suites), sum(c for _, c in suites)))

        for sname, scnt in suites:
            if loaders and (len(suites) == 1 or any('"{}"'.format(sname) in rust_texts[r] for r in loaders)):
                covered_suites += 1
                covered_cases += scnt

    return {
        "total_files": total_files,
        "loaded_files": loaded_files,
        "unloaded_files": total_files - loaded_files,
        "total_suites": total_suites,
        "covered_suites": covered_suites,
        "uncovered_suites": total_suites - covered_suites,
        "total_cases": total_cases,
        "covered_cases": covered_cases,
        "uncovered_cases": total_cases - covered_cases,
        "unloaded_list": unloaded,
    }


def audit_integration_topics(go_root):
    enrolled_file = RUST_ROOT / "difftests" / "result-tests" / "src" / "enrolled_topics.rs"
    enrolled = set(re.findall(r'"([^"]+)"', enrolled_file.read_text(encoding="utf-8")))
    t_dir = go_root / "tests" / "integrationtest" / "t"
    topics = sorted(
        str(p.relative_to(t_dir))[:-5] for p in (t_dir / "planner").rglob("*.test")
    )
    for adj in ADJACENT_INTEG_TOPICS:
        if (t_dir / (adj + ".test")).exists():
            topics.append(adj)
    unenrolled = [t for t in topics if t not in enrolled]
    return {
        "total_topics": len(topics),
        "enrolled_topics": len(topics) - len(unenrolled),
        "unenrolled_topics": len(unenrolled),
        "unenrolled_list": unenrolled,
    }


def main():
    global RUST_ROOT, SCRIPTS_DIR, BASELINE_PATH, DISPOSITIONS_PATH
    args = sys.argv[1:]
    if "--rust-root" in args:
        idx = args.index("--rust-root")
        if idx + 1 >= len(args):
            print("go-planner-test-audit: --rust-root requires a path", file=sys.stderr)
            return 2
        RUST_ROOT = Path(args[idx + 1]).resolve()
        SCRIPTS_DIR = RUST_ROOT / "scripts"
        BASELINE_PATH = SCRIPTS_DIR / "go-planner-test-audit.baseline"
        DISPOSITIONS_PATH = SCRIPTS_DIR / "go-planner-test-audit.dispositions.json"
        args = args[:idx] + args[idx + 2 :]

    positional = [a for a in args if not a.startswith("--")]
    if not positional:
        print(__doc__)
        return 2
    go_root = Path(positional[0]).resolve()
    if not (go_root / "pkg" / "planner").is_dir():
        print("go-planner-test-audit: not a TiDB tree: {}".format(go_root), file=sys.stderr)
        return 2

    dispositions = load_dispositions()
    disp_errors = verify_dead_dispositions(go_root, dispositions)
    if disp_errors:
        for err in disp_errors:
            print("go-planner-test-audit: ERROR: {}".format(err), file=sys.stderr)
        return 1

    go_mentions, rust_test_fns, rust_bench_mentions, rust_texts = index_rust_workspace()

    total_tests = 0
    matched_tests = 0
    dispositioned_tests = 0
    unported_tests = []
    total_benches = 0
    ported_benches = 0
    unported_benches = []

    for test_go in sorted((go_root / "pkg" / "planner").rglob("*_test.go")):
        rel = str(test_go.relative_to(go_root))
        pkg = str(test_go.parent.relative_to(go_root))
        text = test_go.read_text(encoding="utf-8", errors="replace")

        for fn in GO_TEST_FUNC_RE.findall(text):
            if fn == "TestMain":
                continue
            total_tests += 1
            if pkg in dispositions:
                dispositioned_tests += 1
            elif test_is_matched_in_rust(fn, go_mentions, rust_test_fns, rust_texts):
                matched_tests += 1
            else:
                unported_tests.append((rel, fn))

        for bfn in GO_BENCH_FUNC_RE.findall(text):
            total_benches += 1
            if bfn in rust_bench_mentions:
                ported_benches += 1
            else:
                unported_benches.append((rel, bfn))

    golden = audit_golden_jsons(go_root, rust_texts)
    integ = audit_integration_topics(go_root)

    counts = {
        "unported_tests": len(unported_tests),
        "unloaded_golden_files": golden["unloaded_files"],
        "uncovered_golden_suites": golden["uncovered_suites"],
        "uncovered_golden_cases": golden["uncovered_cases"],
        "unenrolled_planner_topics": integ["unenrolled_topics"],
        "unported_benchmarks": len(unported_benches),
    }

    print(
        "go_master_pkg_planner_tests: {} (matched={}, dispositioned={}, unported={})".format(
            total_tests, matched_tests, dispositioned_tests, len(unported_tests)
        )
    )
    print(
        "golden_out_json_files: {} (loaded={}, suites={}/{}, cases={}/{})".format(
            golden["total_files"],
            golden["loaded_files"],
            golden["covered_suites"],
            golden["total_suites"],
            golden["covered_cases"],
            golden["total_cases"],
        )
    )
    print(
        "planner_integration_topics: {} (enrolled={}, unenrolled={})".format(
            integ["total_topics"], integ["enrolled_topics"], integ["unenrolled_topics"]
        )
    )
    print(
        "go_master_benchmarks: {} (ported={}, unported={})".format(
            total_benches, ported_benches, len(unported_benches)
        )
    )

    if "--list" in args:
        print("\nUnenrolled integration topics:")
        for t in integ["unenrolled_list"]:
            print("  - {}".format(t))
        print("\nUnloaded golden *_out.json files ({}):".format(len(golden["unloaded_list"])))
        for f, sc, cc in golden["unloaded_list"]:
            print("  - {} (suites={}, cases={})".format(f, sc, cc))
        print("\nUnported Go Test* functions (first 50 of {}):".format(len(unported_tests)))
        for f, fn in unported_tests[:50]:
            print("  - {}:{}".format(f, fn))

    if "--update" in args:
        BASELINE_PATH.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("go-planner-test-audit: updated baseline {}".format(BASELINE_PATH))
        return 0

    if "--check" in args:
        if not BASELINE_PATH.exists():
            print("go-planner-test-audit: missing baseline {}".format(BASELINE_PATH), file=sys.stderr)
            return 1
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        regressed = []
        for k, v in sorted(counts.items()):
            prev = baseline.get(k, 0)
            if v > prev:
                regressed.append((k, prev, v))
        if regressed:
            for k, prev, now in regressed:
                print(
                    "go-planner-test-audit: REGRESSION {}: {} -> {}".format(k, prev, now),
                    file=sys.stderr,
                )
            return 1
        print("go-planner-test-audit: OK (no metric above baseline)")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
