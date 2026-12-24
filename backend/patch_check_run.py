from pathlib import Path

p = Path("check_run.py")
src = p.read_text(encoding="utf-8")

old = '''            if len(commits) > 1:
                lines.append(f"  [BLOCK] rows come from {len(commits)} different commits: {sorted(commits)}")
                blocking += 1
            elif any(c.endswith("+dirty") for c in commits):
'''

new = '''            # Compare code content, not commit hashes: commits whose result-affecting
            # .py files are identical count as one code version.
            import os as _os, subprocess as _sp
            _here = _os.path.dirname(_os.path.abspath(__file__))
            _skip = [":(exclude)check_run.py", ":(exclude)drop_dirty_rows.py",
                     ":(exclude)analyze_control_experiment.py"]
            _groups = []
            for _c in sorted({c for c in commits if not c.endswith("+dirty")}):
                for _g in _groups:
                    _r = _sp.run(["git", "diff", "--quiet", _g, _c, "--", "*.py"] + _skip,
                                 cwd=_here, capture_output=True)
                    if _r.returncode == 0:
                        break
                else:
                    _groups.append(_c)
            if len(_groups) > 1:
                lines.append(f"  [BLOCK] rows come from {len(_groups)} different code versions: {_groups}")
                blocking += 1
            if any(c.endswith("+dirty") for c in commits):
'''

if src.count(old) != 1:
    print("NO MATCH: expected block found", src.count(old), "times; file not changed")
else:
    Path("check_run.py.bak").write_text(src, encoding="utf-8")
    p.write_text(src.replace(old, new), encoding="utf-8")
    print("patched; backup at check_run.py.bak")
