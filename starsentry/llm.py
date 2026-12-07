"""Two ways to ask Claude for one JSON answer: the Claude Code command line, or the Claude API.

`ClaudeCode` runs `claude -p` once per request. It uses whatever the `claude` command is logged in
with, which can be a Claude subscription, so it needs no API key. All tools are switched off and
the default system prompt is replaced, which makes the call a plain completion.

`ClaudeAPI` uses the `anthropic` SDK and an API key from ANTHROPIC_API_KEY. We have not run this path: this machine has no API key.

Both return the same dict: `data` (the parsed JSON, or None), `error`, `seconds`, `input_tokens`,
`output_tokens`, `cost_usd` (the price at API rates; under a subscription nothing is billed per call).
"""
import json
import os
import shutil
import subprocess
import tempfile
import time

MODEL = "claude-opus-5-5"
# Variables a Claude Code session sets for its child processes. A `claude -p` started from inside
# such a session would attach to it; removing them makes it an ordinary command-line run.
SESSION_VARS = ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "ANTHROPIC_BASE_URL")
SESSION_PREFIXES = ("CLAUDE_CODE_", "CLAUDE_AGENT_SDK_", "CLAUDE_PREVIEW_")
KEEP = ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX")


def plain_env(env=None):
    env = dict(os.environ if env is None else env)
    if "CLAUDECODE" not in env:
        return env
    return {k: v for k, v in env.items()
            if k in KEEP or not (k in SESSION_VARS or k.startswith(SESSION_PREFIXES))}


class ClaudeCode:
    name = "claude-code"

    def __init__(self, model=MODEL, effort="low", timeout=300, executable=None):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.executable = executable or shutil.which("claude")
        if not self.executable:
            raise FileNotFoundError("the `claude` command is not on PATH")
        # An empty folder as working directory: no project settings, no CLAUDE.md, no memory.
        self.cwd = tempfile.mkdtemp(prefix="starsentry-llm-")

    def command(self, system, schema):
        return [self.executable, "-p", "--model", self.model, "--effort", self.effort,
                "--system-prompt", system, "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--setting-sources", "project", "--no-session-persistence",
                "--output-format", "json", "--json-schema", json.dumps(schema)]

    def complete(self, system, user, schema):
        t0 = time.time()
        out = {"data": None, "error": None, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        try:
            p = subprocess.run(self.command(system, schema), input=user, capture_output=True, text=True,
                               encoding="utf-8", timeout=self.timeout, cwd=self.cwd, env=plain_env())
            reply = json.loads(p.stdout)
        except subprocess.TimeoutExpired:
            return {**out, "error": "timeout", "seconds": time.time() - t0}
        except ValueError:
            return {**out, "error": f"no JSON from claude (exit {p.returncode}): {(p.stderr or p.stdout)[:300]}",
                    "seconds": time.time() - t0}
        usage = reply.get("usage") or {}
        out["input_tokens"] = sum(int(usage.get(k) or 0) for k in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        out["output_tokens"] = int(usage.get("output_tokens") or 0)
        out["cost_usd"] = float(reply.get("total_cost_usd") or 0.0)
        if reply.get("is_error") or "structured_output" not in reply:
            out["error"] = f"{reply.get('subtype') or 'no structured output'}: {str(reply.get('result'))[:300]}"
        else:
            out["data"] = reply["structured_output"]
        return {**out, "seconds": time.time() - t0}


class ClaudeAPI:
    name = "claude-api"
    # Opus 5.5 list price per million tokens, for the cost column. Change with the model.
    PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}

    def __init__(self, model=MODEL, effort="low"):
        import anthropic  # not a dependency of the rest of the project

        self.anthropic, self.client = anthropic, anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model, self.effort = model, effort

    def complete(self, system, user, schema):
        t0 = time.time()
        out = {"data": None, "error": None, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        try:
            # Evidence about malware lures can trip a safety classifier. With the server-side
            # fallback a declined request is rerun on another model inside the same call.
            r = self.client.beta.messages.create(
                model=self.model, max_tokens=16000, system=system,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}})
        except self.anthropic.RateLimitError as e:
            return {**out, "error": f"rate limited: {e.message}", "seconds": time.time() - t0}
        except self.anthropic.APIStatusError as e:
            return {**out, "error": f"API error {e.status_code}: {e.message}", "seconds": time.time() - t0}
        except self.anthropic.APIConnectionError:
            return {**out, "error": "network error", "seconds": time.time() - t0}
        u = r.usage
        out["input_tokens"] = (u.input_tokens or 0) + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
        out["output_tokens"] = u.output_tokens or 0
        price_in, price_out = self.PRICE.get(self.model, (0.0, 0.0))
        out["cost_usd"] = (out["input_tokens"] * price_in + out["output_tokens"] * price_out) / 1e6
        if r.stop_reason != "end_turn":
            out["error"] = f"stopped: {r.stop_reason}"
        else:
            out["data"] = json.loads(next(b.text for b in r.content if b.type == "text"))
        return {**out, "seconds": time.time() - t0}


class Canned:
    """For tests and dry runs: answers from a function instead of a model."""
    name = "canned"

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def complete(self, system, user, schema):
        self.calls.append((system, user, schema))
        return {"data": self.answer(user), "error": None, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0,
                "cost_usd": 0.0}
