# Incident Response & Escalation Playbook

## Severity Tiers & Response Windows
Severity 1 (SEV-1) covers full production outage or confirmed secret/data exposure and requires acknowledgement within 15 minutes with status updates every 30 minutes. Severity 2 (SEV-2) covers degraded throughput or non-critical queue backlog and requires acknowledgement within 60 minutes.

## Secret Leak Containment
If an API key, signing secret, or database password is committed to a public git repository, responders must rotate and revoke the exposed credential immediately before rewriting git history. Automated `gitleaks` scans run in pre-push hooks and CI pipelines to block accidental secret commits across the full repository history.

## Post-Incident Review
Within 48 hours of resolving a SEV-1 or SEV-2 incident, the lead engineer publishes a blameless postmortem documenting root cause, detection gap, timeline in UTC, and at least one automated regression test preventing recurrence.
