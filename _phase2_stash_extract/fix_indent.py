"""Fix broken indentation in _receive_loop of session_loop.py."""
from pathlib import Path

p = Path(r"C:\dev\M1_LLM_To_M2_TTS_united\scripts\live_runtime\run_mic_input_obs_realtime_session_loop.py")
lines = p.read_text(encoding="utf-8").splitlines(True)

# Locate the broken async for / break / got_any region.
# Expected structure after fix:
#     audio_f_legacy = ...
#     try:
#         if pipeline_sync: ...
#         while not stop_event.is_set():
#             got_any = False
#             try:
#                 async for msg in session.receive():
#                     if stop_event.is_set():
#                         break
#                     got_any = True
#                     ...
#             except Exception as e:
#                 ...
#             print END...
#     finally:
#         ...

# Find start of _receive_loop
recv_start = None
for i, line in enumerate(lines):
    if line.startswith("async def _receive_loop("):
        recv_start = i
        break
assert recv_start is not None

# Find next top-level def after receive_loop
recv_end = None
for i in range(recv_start + 1, len(lines)):
    if lines[i].startswith("def ") or lines[i].startswith("async def "):
        recv_end = i
        break
assert recv_end is not None

print(f"_receive_loop spans lines {recv_start+1}-{recv_end}")

# Find the broken `break` followed by over-indented `got_any`
fix_from = None
for i in range(recv_start, recv_end):
    if lines[i].lstrip().startswith("async for msg in session.receive()"):
        # Next non-blank meaningful: if stop_event / break / got_any
        for j in range(i + 1, min(i + 10, recv_end)):
            if "got_any = True" in lines[j]:
                # Check if got_any is more indented than the `if stop_event`
                if_line = None
                for k in range(i + 1, j):
                    if "if stop_event.is_set()" in lines[k]:
                        if_line = k
                        break
                if if_line is not None:
                    if_indent = len(lines[if_line]) - len(lines[if_line].lstrip(" "))
                    got_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                    if got_indent > if_indent:
                        fix_from = j
                        print(f"Broken got_any at line {j+1}, if_indent={if_indent}, got_indent={got_indent}")
                        break
        break

assert fix_from is not None

# Dedent everything from got_any through the async-for body by (got_indent - if_indent)
# The async-for body ends just before the `except Exception as e:` that pairs with the
# `try:` wrapping the async for. That except should end up at the same indent as that try.

dedent_by = got_indent - if_indent
print(f"Dedenting lines from {fix_from+1} by {dedent_by} spaces")

# Find the except that should match the inner try (the one with traceback for receive_loop EXCEPTION)
except_line = None
for j in range(fix_from, end):
    if "[session_loop][receive_loop][EXCEPTION]" in lines[j]:
        # walk back to except
        for k in range(j, fix_from, -1):
            if lines[k].lstrip().startswith("except Exception"):
                except_line = k
                break
        break

assert except_line is not None
print(f"except at line {except_line+1}: {lines[except_line]!r}")

# Dedent from fix_from to except_line-1 (the async for body after break)
for k in range(fix_from, except_line):
    stripped = lines[k].lstrip(" ")
    if not stripped:
        continue
    cur_indent = len(lines[k]) - len(stripped)
    new_indent = max(0, cur_indent - dedent_by)
    lines[k] = (" " * new_indent) + stripped
    if not lines[k].endswith("\n"):
        lines[k] += "\n"

# Also fix the except and the following END prints - they may be over-indented relative to try
# Find the try that wraps async for
try_line = None
for k in range(start, start + 20):
    if lines[k].lstrip().startswith("try:"):
        try_line = k
        break
assert try_line is not None
try_indent = len(lines[try_line]) - len(lines[try_line].lstrip(" "))
print(f"try at {try_line+1} indent={try_indent}")

# Fix except indent
exc_stripped = lines[except_line].lstrip(" ")
exc_indent = len(lines[except_line]) - len(exc_stripped)
if exc_indent != try_indent:
    # Dedent except block until we hit the END print's sibling level
    # Find how much the END print is indented
    end_print = None
    for j in range(except_line, end):
        if "[session_loop][receive_loop][END]" in lines[j]:
            end_print = j
            break
    # Dedent except line and its body
    dedent_exc = exc_indent - try_indent
    # except body goes until end_print (exclusive) - the END print should be at try_indent
    # Find where except body ends: lines more indented than except, until END print
    for k in range(except_line, end):
        if not lines[k].strip():
            continue
        stripped = lines[k].lstrip(" ")
        cur = len(lines[k]) - len(stripped)
        if k == except_line:
            lines[k] = (" " * try_indent) + stripped
            if not lines[k].endswith("\n"):
                lines[k] += "\n"
            continue
        # END print and subsequent should be at try_indent (siblings of try/except)
        if "[session_loop][receive_loop][END]" in lines[k] or \
           "[session_loop][receive_loop] receive() ended" in lines[k] or \
           (lines[k].lstrip().startswith("if not got_any") and cur >= try_indent):
            # These should be at try_indent
            target = try_indent
            if cur != target:
                lines[k] = (" " * target) + stripped
                if not lines[k].endswith("\n"):
                    lines[k] += "\n"
            # also fix body of if not got_any
            continue
        # except body
        if cur > try_indent:
            target = try_indent + 4 + (cur - exc_indent - 4 if cur > exc_indent else 0)
            # simpler: relative
            target = cur - (exc_indent - try_indent)
            lines[k] = (" " * target) + stripped
            if not lines[k].endswith("\n"):
                lines[k] += "\n"

# Also need to fix the finally body and anything between END print and finally
# Re-read after first pass - actually let's rewrite more carefully.

# Simpler nuclear option: find async for, rewrite from got_any through end of while with correct structure
# by taking content and re-indenting relative to async for.

p.write_text(text, encoding="utf-8")

# Second pass: fix got_any nesting and remaining structure using compile feedback
# Just do a targeted fix of got_any first
lines = p.read_text(encoding="utf-8").splitlines(True)
for i, line in enumerate(lines):
    if "async for msg in session.receive()" in line:
        async_indent = len(line) - len(line.lstrip(" "))
        # find break
        for j in range(i+1, i+8):
            if lines[j].lstrip().startswith("break"):
                break_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                # fix got_any if over-indented
                for k in range(j+1, j+5):
                    if "got_any = True" in lines[k]:
                        stripped = lines[k].lstrip(" ")
                        cur = len(lines[k]) - len(stripped)
                        if cur >= break_indent:
                            lines[k] = (" " * async_indent) + "    " + "got_any = True\n"
                            print(f"Fixed got_any at {k+1}")
                        break
                break
        break

p.write_text("".join(lines), encoding="utf-8")

# Now do a more robust full dedent of async-for body
lines = p.read_text(encoding="utf-8").splitlines(True)
for i, line in enumerate(lines):
    if "async for msg in session.receive()" in line:
        async_indent = len(line) - len(line.lstrip(" "))
        body_indent = async_indent + 4
        # find except Exception for receive_loop
        for j in range(i+1, len(lines)):
            if "[session_loop][receive_loop][EXCEPTION]" in lines[j]:
                for k in range(j, i, -1):
                    if lines[k].lstrip().startswith("except Exception"):
                        except_line = k
                        break
                break
        print(f"async for at {i+1} indent={async_indent}, except at {except_line+1}")

        # Everything between async for and except should be body of async for
        # got_any should be at body_indent
        # Currently after our partial fixes, content from got_any to except may be wrong

        # Find got_any
        for j in range(i+1, except_line):
            if "got_any = True" in lines[j]:
                got_line = j
                break

        # Re-indent from got_any to except-1:
        # We need to figure out the "intended" relative structure from original.
        # Strategy: find minimum indent of non-blank lines in this range that are
        # "top-level" statements of the async for body.
        # Then shift so that minimum becomes body_indent.

        # Actually the ORIGINAL structure (from git e4c1204 / phase1) had got_any at
        # same level as `if stop_event`. So take all content, find how much got_any
        # is over-indented relative to body_indent, and shift the whole range.
        got_indent = len(lines[got_line]) - len(lines[got_line].lstrip(" "))
        shift = got_indent - body_indent
        print(f"got_any line {got_line+1} indent={got_indent}, body_indent={body_indent}, shift={shift}")
        if shift != 0:
            for k in range(got_line, except_line):
                if not lines[k].strip():
                    continue
                stripped = lines[k].lstrip(" ")
                cur = len(lines[k]) - len(stripped)
                new_indent = max(0, cur - shift)
                lines[k] = (" " * new_indent) + stripped
                if not lines[k].endswith("\n"):
                    lines[k] += "\n"

        # Fix except to match try
        for k in range(start, start+15):
            if lines[k].lstrip().startswith("try:"):
                try_line = k
                break
        try_indent = len(lines[try_line]) - len(lines[try_line].lstrip(" "))
        # Find except
        for k in range(start, end):
            if "[session_loop][receive_loop][EXCEPTION]" in lines[k]:
                for m in range(k, start, -1):
                    if lines[m].lstrip().startswith("except Exception"):
                        except_line = m
                        break
                break
        stripped = lines[except_line].lstrip(" ")
        lines[except_line] = (" " * try_indent) + stripped
        if not lines[except_line].endswith("\n"):
            lines[except_line] += "\n"
        # Dedent except body
        m = except_line + 1
        while m < end:
            if not lines[m].strip():
                m += 1
                continue
            stripped = lines[m].lstrip(" ")
            cur = len(lines[m]) - len(stripped)
            # END print should be sibling of try/except
            if "[session_loop][receive_loop][END]" in lines[m] or \
               "receive() ended; restart" in lines[m] or \
               lines[m].lstrip().startswith("if not got_any"):
                break
            if cur <= try_indent:
                break
            # keep relative structure inside except
            lines[m] = (" " * (try_indent + 4)) + stripped
            if not lines[m].endswith("\n"):
                lines[m] += "\n"
            # For nested content under except, this flattens - but except body is flat enough
            m += 1

        # Fix END print and following to try_indent
        for k in range(except_line, end):
            if not lines[k].strip():
                continue
            stripped = lines[k].lstrip(" ")
            if "[session_loop][receive_loop][END]" in lines[k] or \
               "receive() ended; restart" in lines[k] or \
               stripped.startswith("if not got_any") or \
               stripped.startswith("await asyncio.sleep"):
                # Determine proper indent
                if stripped.startswith("await asyncio.sleep") and "receive() ended" not in "".join(lines[max(0,k-3):k]):
                    # body of if not got_any
                    lines[k] = (" " * (try_indent + 4)) + stripped
                else:
                    lines[k] = (" " * try_indent) + stripped
                if not lines[k].endswith("\n"):
                    lines[k] += "\n"

        p.write_text("".join(lines), encoding="utf-8")
        print(f"Dedented body {start+1}-{end}")
        break

# Verify compile
import py_compile
try:
    py_compile.compile(str(p), doraise=True)
    print("COMPILE OK")
except py_compile.PyCompileError as e:
    print("COMPILE FAIL:", e)
