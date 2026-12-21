<div align="center">

# ⚡ Aether
**A 100% Offline-First, Ultra-Fast Local AI Companion & Daily Productivity System for Ubuntu Linux**

[![Platform](https://img.shields.io/badge/Platform-Ubuntu%20Linux-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![AI Engine](https://img.shields.io/badge/Engine-Ollama%20Local%20LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Privacy](https://img.shields.io/badge/Privacy-100%25%20Offline-00C853?style=for-the-badge)](https://github.com/Skroha)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

*No Cloud. Zero Subscriptions. Zero Data Leaks. Built for deep focus and real accountability.*

</div>

---

## 🚀 Why Aether? (Core Advantages)

* **100% Offline & Private:** Everything runs locally on your machine using Ollama and local storage. Your tasks, logs, and personal memory never leave your laptop.
* **Proactive Accountability (Not Passive):** Unlike ordinary chatbots that wait for you to open them, Aether runs a lightweight daemon with periodic check-ins.
* **Native Desktop Feel:** Lightweight GTK/WebKit2 native shell with top-bar tray integration.

---

## ✨ Key Features

* **Smart Task & Exam Manager:** Track tasks and deadlines easily.
* **Proactive Check-In vs. Pomodoro:**
  * **Check-In Interval (`/timer`):** Configures how often the background system checks in with you to review progress.
  * **Pomodoro / Focus Mode:** Dedicated focus periods (e.g., 25 or 50 minutes) combined with break cycles where accountability notifications are muted.
* **Persistent Local Memory:** Remembers your name, facts, and daily logs locally.

---

## ⚡ Installation & Building

To build a single-file executable using **PyInstaller**:

```bash
./build.sh
```

This creates a standalone binary in `dist/aethercli`.

🛠 **Built With**
* Core Logic: Python 3, GTK / WebKit2 Native Shell
* Local AI: Ollama
* Distribution: PyInstaller Single-File Executable
* Storage: SQLite & Local JSON

👤 **Author & License**
SK Tamgid Rohan  
License: MIT
