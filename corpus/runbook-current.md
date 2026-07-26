---
source_id: runbook-current
title: "Platform Engineering Runbook"
doc_date: 2026-02-10
version: v4
authority: 2
---

# Platform Engineering Runbook (v4)

## Deployments

All services deploy through **GitHub Actions** (`deploy.yml` in each service repo). Merging to
`main` triggers a canary deploy to 5% of traffic for 30 minutes before full rollout. Manual
deploys are disabled outside of incident response.

## Rollbacks

Roll back with `helm rollback <service> <revision>` — revisions are listed by
`helm history <service>`. A rollback automatically pages the service owner and posts to
`#deploys`. Do **not** roll back the database schema without a migration review.

## On-call

The on-call rotation is **weekly**, Monday 09:00 to Monday 09:00, managed in PagerDuty.
Primary and secondary are both paged for SEV-1. Handoff notes are mandatory and live in the
`#oncall-handoff` channel.

## Database failover

Postgres failover is **automatic** via Patroni; a replica is promoted within ~30 seconds.
After an automatic failover, verify replication lag on the new primary and file an incident
retro ticket. Manual failover is only for planned maintenance windows.
