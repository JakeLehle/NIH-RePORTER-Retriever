# Project Rules

## Scheduling
- **Universal:** When scheduling wait/check-in wakeups for any long-running task,
  use a maximum interval of **10 minutes** (`schedule_wakeup` with `delay` ≤ `10m`,
  or a `cron` that fires every ≤ 10 min). Never schedule a wakeup more than 10 min
  out, regardless of how long the underlying task is expected to take. Prefer
  shorter (2–5 min) during sensitive phases (e.g., summarization, deploy, CI).
