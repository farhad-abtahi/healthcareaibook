# Volume 2: Implementation, Governance, and Clinical Translation

_Artificial Intelligence in Healthcare, Volume 2_

> **Status: Coming soon.** Volume 2 is in final production. The notebooks below are available now; the editable governance templates from the appendices will be added here on release.

This directory holds the **5 hands-on notebooks** for Volume 2. Where Volume 1 is notebook-heavy, Volume 2 pairs a focused set of notebooks with a library of governance templates and checklists drawn from the appendices.

**Central theme:** regulatory clearance is necessary but not sufficient. FDA clearance or CE marking shows that a device met performance thresholds on validation data at one point in time. It does not guarantee performance at your organization, with your patients, in your workflow, or over time.

## Naming convention

Files follow `notebook_NL_title.ipynb`, where `N` is the chapter number and `L` is a letter sequence within the chapter, matching the in-book labels (1A, 2A, 2B, 5A, 6A).

## Notebook index

| Notebook | Title | Key skills | Chapter |
|---|---|---|---|
| [`1A`](notebook_1A_drift_detection.ipynb) | Drift Detection | Distribution shift monitoring, drift metrics, alert rules | Chapter 1: Clinical Validation and Evidence |
| [`2A`](notebook_2A_data_poisoning.ipynb) | Data Poisoning and Robust Training | Poisoning attacks, harm to patient groups, limits of outlier removal | Chapter 2: Security, Privacy, and Robustness |
| [`2B`](notebook_2B_byzantine_fl.ipynb) | Byzantine-Robust Federated Learning | Byzantine fault tolerance, robust aggregation | Chapter 2: Security, Privacy, and Robustness |
| [`5A`](notebook_5A_alert_design.ipynb) | Alert Design and Threshold Optimization | Clinical alert design, alert fatigue, threshold tuning | Chapter 5: Deployment and Integration |
| [`6A`](notebook_6A_success_metrics.ipynb) | Success Metrics and ROI Analysis | Healthcare AI success metrics, ROI and value analysis | Chapter 6: AI Maturity and Success Metrics |

To run the notebooks on your own computer, install the packages in [`vol 1 notebooks/requirements.txt`](../vol%201%20notebooks/requirements.txt).

## Governance templates and checklists (added on release)

The Volume 2 appendices provide editable tools designed for direct use in your work:

| Source | Resource | Contents |
|---|---|---|
| Appendix A | Regulatory Checklists | FDA and EU MDR submission checklists |
| Appendix B | Lifecycle Crosswalk | End-to-end mapping of ISO, FDA, and EU AI Act obligations across the AI lifecycle |
| Appendix C | Implementation Playbook | AI system inventory, in-house production checklist, RACI templates, go/no-go and go-live readiness checklists, downtime and incident-response templates, 30/60/90-day review templates, retirement criteria |

## Chapters

Ten chapters across five parts:

- **Part I: Validation and Security.** Clinical Validation and Evidence; Security, Privacy, and Robustness.
- **Part II: Regulatory and Procurement.** Regulatory Pathways (FDA and EU); Procurement and Vendor Management.
- **Part III: Implementation.** Deployment and Integration; AI Maturity and Success Metrics.
- **Part IV: Evaluation and Synthesis.** The Seven Journeys (Implementation Analysis); Critical Reading of AI Research; Evaluating Vendors and Technology Claims.
- **Part V: Looking Forward.** Advanced and Emerging Topics.

## About this volume

Volume 2 moves from how AI works to how it reaches patients safely and effectively, covering clinical validation, security and robustness, regulatory pathways, procurement, deployment and EHR integration, maturity and governance, critical reading of AI evidence, and the evaluation of vendor claims.

Authors: Farhad Abtahi and Fernando Seoane. First Edition, 2026.

Back to the [repository home](https://github.com/farhad-abtahi/healthcareaibook).
