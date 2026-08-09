# Project Roadmap

This document outlines the vision, strategic goals, and planned feature roadmap for the project.

> **Note:** Priorities and timelines are tentative and subject to change based on project requirements and feedback.

---

## Status Legend

- 🟢 **Completed** — Feature delivered in a release.
- 🟡 **In Progress** — Active development under way.
- 🔵 **Planned** — High priority, scheduled for near-term release.
- ⚪ **Backlog** — Under consideration for future cycles.

---

## Completed 🟢

- [x] **Initial Pipeline Setup & OCR Utilities**: Core video processing pipeline, ROI text detection, and subtitle extraction.  
  - *Est. Completion / Done:* `2026-08-09`

---

## In Progress 🟡

- [ ] **Live Detection & Frame Filtering Optimization**: Enhancing ROI-based live character detection performance and reducing frame processing overhead.  
  - *Est. Completion:* `2026-08-25`

- [ ] **Multilingual Audio Alignment & Subtitle Sync**: Fine-tuning timestamp alignment between speech recognition output and translated subtitles.  
  - *Est. Completion:* `2026-09-05`

---

## Planned 🔵

- [ ] **Long-Form Video Condensation & Translation**: Automatically condense full-length session videos (e.g. 8–9 hours) into concise 15–30 minute summaries/highlights with multilingual voiceover and subtitle support in any target language.  
  - *Est. Completion:* `2026-09-30`

- [ ] **Automated Highlight & Key-Moment Extraction**: AI-driven scene change and key event identification for long event sessions.  
  - *Est. Completion:* `2026-10-15`

---

## Backlog ⚪

- [ ] **Modular Extensions & Custom Plugin Interface**: Pluggable framework allowing external developers to attach custom image/video transformers.  
  - *Est. Completion:* `2026-11-30`

- [ ] **Cloud-Native Batch Distribution & GPU Scaling**: Multi-tenant distributed worker queues for processing large batches of concurrent video streams.  
  - *Est. Completion:* `2027-01-15`

---

## Proposing Roadmap Items

To suggest a new feature or improvement for this roadmap:
1. Submit a Feature Request issue in the repository.
2. Outline the use case, expected benefits, and technical considerations.
