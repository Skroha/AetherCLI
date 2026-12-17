Markdown
<div align="center">

# ⚡ Aether
**A 100% Offline-First, Ultra-Fast Local AI Companion & Daily Productivity System for Ubuntu Linux**

[![Platform](https://img.shields.io/badge/Platform-Ubuntu%20Linux-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![AI Engine](https://img.shields.io/badge/Engine-Ollama%20Local%20LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Privacy](https://img.shields.io/badge/Privacy-100%25%20Offline-00C853?style=for-the-badge)](https://github.com/Skroha)
[![License](https://img.shields.io/badge/License-Proprietary-blue?style=for-the-badge)](#license)

*No Cloud. Zero Subscriptions. Zero Data Leaks. Built for deep focus and real accountability.*

</div>

---



| AI Companion & Smart Task Planner | Interactive Visual Workflow Board |
| :---: | :---: |
| ![Aether Chat Interface](assets/aether-chat.jpg) | ![Aether Workflow Board](assets/aether-workflow.jpg) |

---

## 🚀 Why Aether? (Core Advantages)

* **100% Offline & Private:** Everything runs locally on your machine using Ollama (`qwen3:8b`, `qwen2.5:3b`, etc.) and local JSON storage. Your tasks, logs, and personal memory never leave your laptop.
* **Ultra-Fast 3-Tier Hybrid Engine:** Instant zero-LLM responses (`<5ms`) for daily queries, tasks, and memory recall, fast micro-prompts for casual chat, and full tool-calling for complex actions.
* **Banglish & English Understanding → Crisp English Output:** Naturally understands English, Banglish (Romanized Bengali), and Bengali inputs—while strictly replying in clear, natural English to eliminate hallucinations.
* **Proactive Accountability (Not Passive):** Unlike ordinary chatbots that wait for you to open them, Aether runs a lightweight system tray daemon with periodic check-ins and deadline-based motivation nudges.
* **Native Desktop Feel:** Lightweight GTK/WebKit2 native shell with autostart on login and top-bar tray integration—zero heavy Electron bloat.

---

## ✨ Key Features & Use Cases

* **Smart Task & Exam Manager:** Add tasks and upcoming exams with dates via the calendar picker or natural chat (`"kal exam"`, `"24 tarikh assignment"`). Automatically sorted chronologically so earliest deadlines always stay on top.
* **Visual Workflow Board (`What to Do` vs `What I Did`):**
  * **Planned Pipeline:** Shows your upcoming roadmap (`Dec 21 ──▶ Dec 23 ──▶ Dec 26`) in a draggable node-and-arrow graph.
  * **Actual Activity Log:** Track what you actually did during the day (e.g., `project`, `game`, `sleeping`) with timestamps and run **Compare & Analyze** for AI insights.
  * **Date-Wise History:** Browse past days to review completed work and actual habits.
* **Persistent Local Memory:** Remembers your name, upcoming exams, facts, and daily logs locally (`tasks.json`, `profile.json`, `daily_logs.json`) with instant recall.
* **Proactive Check-In & Companion:** Configurable check-in intervals (`15m`, `30m`, `60m`, or `Off`), focus timer (`/timer 30`), and quick commands (`/add`, `/done`, `/remember`, `/event`).
* **Smart Slash Commands:** Quickly manage your day right from the chat box without touching a mouse.

---

## ⚡ 1-Click Install (Ubuntu Linux)

Install **Aether** from your terminal in a single command *(requires Ubuntu 22.04+ and [Ollama](https://ollama.com/))* :

```bash
curl -fsSL [https://raw.githubusercontent.com/Skroha/Aether-App/main/install.sh](https://raw.githubusercontent.com/Skroha/Aether-App/main/install.sh) | bash


Manual Binary Install
Download the latest compiled Aether binary from the Releases page.

Make it executable and run:

Bash
chmod +x Aether && ./Aether
🛠 Built With
Core Logic: Python 3, GTK / WebKit2 Native Shell

Local AI: Ollama (qwen3:8b, qwen2.5:3b)

Distribution: Nuitka Native C-Binary Compilation

Storage: Persistent Local JSON (tasks.json, daily_logs.json, profile.json)

🗺 Roadmap
[ ] Offline voice wake-word & speech-to-text

[ ] Weekly Pomodoro & productivity analytics reports

[ ] One-click .deb installer package for Ubuntu/Debian

[ ] Optional encrypted local backup & calendar sync

👤 Author & License
SK Tamgid Rohan

GitHub: @Skroha

License: All Rights Reserved (Proprietary). Source code is kept private; distributed strictly as compiled releases for end-user use.
