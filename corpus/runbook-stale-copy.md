---
source_id: runbook-stale-copy
title: "Platform Runbook (team wiki copy)"
doc_date: 2024-06-20
version: v2
authority: 1
---

# Platform Runbook — team wiki copy

*Copied from the platform team's runbook for quick reference.*

## Deployments

All services deploy through **Jenkins** (`platform-deploy` job). Deploys require a green build
on the release branch and a manual approval click from a team lead. Deploy windows are
Tuesday–Thursday, 10:00–16:00 only.

## Rollbacks

To roll back, run the `rollback.sh` script from the `platform-tools` repo with the previous
build number: `./rollback.sh <service> <build>`. Notify `#platform` manually after rolling back.

## On-call

The on-call rotation is **biweekly** (two-week shifts), managed in a shared spreadsheet.
Only the primary is paged; escalate to secondary manually if unreachable for 15 minutes.

## Database failover

Postgres failover is **manual**: page the DBA on duty, who promotes the replica using the
`pg_promote` checklist. Expect 5–10 minutes of write downtime during promotion.
