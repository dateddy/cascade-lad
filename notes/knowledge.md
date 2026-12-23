# Knowledge

Facts about this repo and its environment that took effort to find out. The agent adds a line here when it needed
3 or more tries to find the right way, or when you corrected a wrong claim about the repo.
Line format: `- <fact>; <the right way> (verified YYYY-MM-DD: <command or evidence>)`.
Not here: bugs (dbg journal), decisions (decisions.md), agent mistakes (FAILURES.md).

- Two verify scripts read .agentkit.json differently: .agentkit/scripts/verify.py (hook, unified keys verify.tests) and the skill vf .agentkit/skills/verifying-changes/scripts/verify.py (reads verify.test only, else probes system python, which lacks coverage, and skips tests); keep both verify.test and verify.tests until the skill copy is upgraded, and check with `vf --detect` that the test line says "set in .agentkit.json" (verified 2026-11-19: vf --detect after dropping verify.test showed "pytest not runnable")
- Bash tool heredocs on this Windows setup collapse backslash escapes (a `"\\n"` typed inside a Python string in the heredoc reached the file as a real newline, `"\\r"` as a raw CR) in Python code written to files; use the Edit tool for lines with escapes, or build them with chr(92) (verified 2026-11-20: report.py return line split across lines, test_report.py assert held a raw CR)
- LogADEmpirical default branch is `master` (not `main`); web-fetch of the repo 404s, read files with `gh api repos/LogIntelligence/LogADEmpirical/contents/<path>?ref=master -H "Accept: application/vnd.github.raw"` (verified 2026-11-26: gh api .../LogADEmpirical --jq .default_branch -> master)
- `tokenizers` 1.0 has no `encode`/`encode_batch`/`get_vocab_size` on `Tokenizer` (encoding moved to `CompiledTokenizer`); for one-off token counts run `uv run --with "tokenizers<1" --with huggingface_hub python <script>`, which leaves pyproject and uv.lock alone (verified 2026-12-23: dir(Tokenizer) on 1.0.0; encode_batch works on <1)
