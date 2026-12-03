# 5G NR n78 Remediation Runbook

- If PRB utilization exceeds 85.0%, enable inter-cell load balancing and offload non-GBR bearers.
- If SINR drops below 3.0 dB, check neighboring PCI interference and adjust antenna downtilt by 2 degrees.
- If BLER exceeds 10.0%, lower MCS ceiling temporarily and verify UL/DL HARQ retransmission counters.
- Escalate persistent `congestion_interference` cells after 3 consecutive 15-minute KPI windows.
