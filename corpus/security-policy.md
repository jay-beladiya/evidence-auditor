---
source_id: security-policy
title: "Information Security Policy"
doc_date: 2026-03-12
version: v2
authority: 3
---

# Information Security Policy

## Authentication

All company accounts require **MFA using a hardware key or authenticator app** — SMS codes are
not accepted. Passwords must be at least 14 characters and managed through the company
password manager (1Password). Shared credentials are prohibited; service accounts must be
requested through IT with a named owner.

## Devices

Company laptops must have **full-disk encryption enabled** (FileVault on macOS, BitLocker on
Windows) and screen lock at 5 minutes. Personal devices may access email and Slack only
through MDM-enrolled profiles.

## Data handling

Customer data may only live in approved systems (the production database, the data warehouse,
and Zendesk). Exporting customer data to spreadsheets or personal drives is prohibited.
Report suspected incidents to `security@company.com` within 1 hour of discovery.

## Access reviews

Quarterly access reviews are mandatory for all production systems. Access not reviewed within
the quarter is automatically revoked.
