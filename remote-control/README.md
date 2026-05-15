# 📱 Remote Control — Continue Local Sessions from Anywhere

**Drive a running Claude Code session from your phone, tablet, or any browser.**

> Start a task at your desk. Pick it up from the couch. Or hand it off mid-session without losing a line of context.

---

## What It Is

Remote Control connects [claude.ai/code](https://claude.ai/code) or the Claude mobile app to a Claude Code session running **on your machine**. Claude keeps running locally the entire time — your filesystem, MCP servers, tools, and project config all stay in place. The web or mobile interface is just a window into that local session.

This is different from [Claude Code on the web](https://code.claude.com/docs/en/claude-code-on-the-web), where sessions run on Anthropic cloud infrastructure. Remote Control sessions run on **your** machine.

**Requires:** Claude Code v2.1.51+, Pro/Max/Team/Enterprise subscription (not API keys).

---

## The Problem It Solves

You're deep in a debugging session. Builds are running. Context is built up. You need to step away from your desk.

Without Remote Control, you either:
- Kill the session and lose all context
- Leave your machine sitting there, unattended
- Try to work through SSH in a cramped mobile terminal

Remote Control lets you pick up the exact session — history, context, tools, everything — from your phone or any browser.

---

## Quick Start

### 1. Check your version

```bash
claude --version
# Need 2.1.51 or later
```

### 2. Authenticate with a claude.ai account

```bash
claude
/login
# Choose the claude.ai option (NOT an API key)
```

> Remote Control requires claude.ai OAuth. API keys don't work. If `ANTHROPIC_API_KEY` is set in your environment, unset it first.

### 3. Start a Remote Control session

Navigate to your project directory, then pick your mode:

**Server mode** — stays running, accepts multiple connections:
```bash
claude remote-control
# or with a custom name
claude remote-control --name "My Project"
```

**Interactive mode** — full local terminal + remote access at the same time:
```bash
claude --remote-control
# or
claude --rc "My Project"
```

**From an existing session** — promote a running session to remote:
```
/remote-control
/remote-control My Project
```

### 4. Connect from another device

When the session starts, you'll see a URL like:
```
https://claude.ai/code/sessions/...
```

Open it on any device, or scan the QR code (press spacebar in server mode to toggle it). You can also open [claude.ai/code](https://claude.ai/code) and find it by name in the session list.

---

## Invocation Modes

### Server Mode (`claude remote-control`)

Runs as a dedicated server in your terminal. Waits for connections, displays a session URL, and shows tool activity while sessions are active.

```bash
claude remote-control
claude remote-control --name "API Migration"
claude remote-control --spawn worktree   # each connection gets its own git worktree
claude remote-control --capacity 5       # max 5 concurrent sessions
```

| Flag | Description |
|------|-------------|
| `--name "..."` | Custom session title shown in the session list |
| `--spawn same-dir` | (default) All sessions share the current directory |
| `--spawn worktree` | Each session gets an isolated git worktree |
| `--spawn session` | Single-session mode — rejects additional connections |
| `--capacity N` | Max concurrent sessions (default 32) |
| `--verbose` | Show detailed connection and session logs |
| `--sandbox` / `--no-sandbox` | Toggle filesystem/network sandboxing |

Press `w` at runtime to toggle between `same-dir` and `worktree` modes.

### Interactive Mode (`claude --remote-control`)

Gives you a normal interactive Claude Code session in your terminal that's *also* remotely accessible. You can type messages locally and from the web/mobile simultaneously — the conversation stays in sync.

```bash
claude --remote-control
claude --rc "Refactor Sprint"
```

### In-Session Command (`/remote-control`)

Already in a session? Enable Remote Control without restarting:

```text
/remote-control
/remote-control My Project
/rc
```

This carries over your full conversation history. The `--verbose` and `--sandbox` flags aren't available via this command.

---

## How Sessions Are Named

The title shown in the session list is chosen in this order:

1. The name you passed explicitly (`--name`, `--remote-control "Name"`, `/remote-control Name`)
2. The title set with `/rename`
3. The last meaningful message in conversation history
4. Auto-generated: `hostname-graceful-unicorn`

To set a default hostname prefix for auto-generated names:

```bash
export CLAUDE_REMOTE_CONTROL_SESSION_NAME_PREFIX="workstation"
# → workstation-graceful-unicorn
```

Or use the flag:
```bash
claude remote-control --remote-control-session-name-prefix "workstation"
```

---

## Enable Remote Control for All Sessions

By default, Remote Control only activates when you explicitly invoke it. To make it automatic for every interactive session:

```
/config
# Enable "Enable Remote Control for all sessions" → true
```

Or toggle it in the Desktop app: **Settings → Claude Code → Enable remote control by default**.

With this on, each Claude Code process registers one remote session automatically.

---

## Mobile Push Notifications

When Remote Control is active, Claude can push notifications to your phone when a task finishes or it needs a decision from you.

**Requires:** Claude Code v2.1.110+

**Setup:**
1. Install the [Claude iOS app](https://apps.apple.com/us/app/claude-by-anthropic/id6473753684) or [Android app](https://play.google.com/store/apps/details?id=com.anthropic.claude)
2. Sign in with the same account used for Claude Code
3. Allow notifications when the OS prompts you
4. In Claude Code: `/config` → enable **Push when Claude decides**

**Request a push in your prompt:**
```
Run the full test suite and notify me when it's done
```

**Troubleshooting:**
- `/config` shows **No mobile registered** → open the Claude app on your phone to refresh its push token
- iOS: check Focus modes and notification summaries (Settings → Notifications → Claude)
- Android: exempt Claude from battery optimization

---

## Connection and Security

Remote Control makes **outbound HTTPS requests only** — no inbound ports are opened on your machine. When you start a session, it registers with the Anthropic API and polls for work. The web/mobile client communicates back through a streaming connection routed via Anthropic servers.

All traffic travels over TLS. Multiple short-lived credentials are used, each scoped to a single purpose and expiring independently. The session URL alone doesn't grant access — authentication is required to join.

---

## Practical Patterns

### Long builds and tests

```bash
cd /my/project
claude remote-control --name "CI Debug"
```

Start the task in your terminal, then switch to your phone. Claude will ping you when it needs input — or push a notification when it's done.

### Isolated parallel work

```bash
claude remote-control --spawn worktree --name "Feature Work"
```

Each remote connection gets its own git worktree, so multiple sessions can work on the same repo without stepping on each other's files.

### Session from any browser

```bash
claude --rc "Quick Fix"
```

The session URL appears immediately. Open it on any browser — your office computer, a borrowed laptop, a tablet. All pointing at the same local process.

### Survive a network outage

Remote Control automatically reconnects when your machine comes back online after a temporary network drop. If your machine is offline for more than ~10 minutes, the session times out and you'll need to start a new one.

---

## Limitations

- **One remote session per interactive process.** Use server mode for multiple concurrent sessions.
- **The local process must keep running.** Closing the terminal ends the session.
- **Network outages > ~10 minutes** cause session timeout. Run `claude remote-control` again to restart.
- **Ultraplan disconnects Remote Control.** Both use the claude.ai/code interface; only one can be connected at a time.
- **Some commands are local-only**: `/mcp`, `/plugin`, `/resume` (interactive pickers). Commands that produce text output work fine from mobile and web.

---

## Troubleshooting

### "Remote Control requires a claude.ai subscription"

Not authenticated with a claude.ai account. Run `claude auth login` and pick the claude.ai option. Unset `ANTHROPIC_API_KEY` from your environment first if it's set.

### "Remote Control requires a full-scope login token"

You're using a long-lived token from `claude setup-token` or `CLAUDE_CODE_OAUTH_TOKEN`. These are inference-only and can't establish Remote Control. Run `claude auth login` instead.

### "Remote Control is not yet enabled for your account"

Check for these environment variables and unset them:
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`
- `DISABLE_TELEMETRY`
- `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY`

If none are set, run `/logout` then `/login` to refresh.

### "Remote Control is disabled by your organization's policy"

Run `/status` to check your login method. Four possible causes:
1. Authenticated with an API key — run `/login` with a claude.ai account
2. Team/Enterprise admin hasn't enabled it — admin goes to [claude.ai/admin-settings/claude-code](https://claude.ai/admin-settings/claude-code) and turns on **Remote Control**
3. Admin toggle is grayed out — data retention policy is incompatible; contact Anthropic support
4. Managed settings have `disableRemoteControl` set — IT policy, not something you can change yourself

### "Remote credentials fetch failed"

Re-run with verbose logging:
```bash
claude remote-control --verbose
```

Common causes: not signed in, or a firewall/proxy blocking outbound HTTPS on port 443.

---

## Remote Control vs Other Approaches

| | Trigger | Claude runs | Setup | Best for |
|---|---|---|---|---|
| **Remote Control** | Drive from browser/mobile | Your machine | `claude remote-control` | Steering in-progress local work |
| **[Dispatch](https://code.claude.com/docs/en/desktop#sessions-from-dispatch)** | Message from Claude mobile app | Your machine (Desktop) | Pair mobile with Desktop | Delegating while you're away |
| **[Claude Code on the web](https://code.claude.com/docs/en/claude-code-on-the-web)** | Any | Anthropic cloud | No local setup needed | Work without cloning a repo |
| **[Channels](https://code.claude.com/docs/en/channels)** | Push from Telegram/Discord/custom | Your machine | Install a channel plugin | Reacting to external events |
| **[Scheduled tasks](https://code.claude.com/docs/en/scheduled-tasks)** | Schedule | CLI/Desktop/cloud | Pick a frequency | Recurring automation |

---

## Further Reading

- [Official Remote Control docs](https://code.claude.com/docs/en/remote-control)
- [Claude Code on the web](https://code.claude.com/docs/en/claude-code-on-the-web)
- [Authentication](https://code.claude.com/docs/en/authentication)
- [CLI reference](https://code.claude.com/docs/en/cli-reference)
- [Security model](https://code.claude.com/docs/en/security)
