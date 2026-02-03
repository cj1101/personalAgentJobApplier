# Job Bot Setup Guide (Windows)

This guide walks you through setting up the autonomous job application bot on Windows.

## Prerequisites

- Python 3.10+ installed and added to PATH
- Google Chrome installed (for browser automation)
- Ollama installed ([https://ollama.com/download](https://ollama.com/download))
- A Google AI API key for Gemini ([https://aistudio.google.com/apikey](https://aistudio.google.com/apikey))

---

## Step 1: Create Virtual Environment

Open **Command Prompt** or **PowerShell** in the project directory and run:

```cmd
cd C:\Users\charl\CodingProjets\personalAgentJobApplier
python -m venv venv
venv\Scripts\activate
```

---

## Step 2: Install Python Dependencies

```cmd
pip install -r requirements.txt
```

---

## Step 3: Install Playwright Browsers

```cmd
playwright install chromium
```

---

## Step 4: Pull Ollama Model

Make sure Ollama is running, then pull the local LLM:

```cmd
ollama pull gemma3:27b
```

---

## Step 5: Set Environment Variables

Create a `.env` file in the project root or set these in your environment:

```cmd
set GOOGLE_API_KEY=your_gemini_api_key_here
```

Or create a `.env` file:

```
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## Step 6: Configure Your Profile

Edit `config/profile.yaml` with your personal information:

- Contact details
- Education history
- Work experience (corporate and service)
- Legal work authorization status

---

## Step 7: Add Your Resume

Place your resume file at:

```
assets/resume.pdf
```

---

## Step 8: Create Bridge Directories

The WhatsApp bridge requires these folders:

```cmd
mkdir bridge\attachments
```

---

## Step 9: Run the Bot

**Option A: Run as daemon (system tray)**

```cmd
python main_daemon.py
```

**Option B: Run a single cycle manually**

```cmd
python -m src.job_crew --mode corporate
python -m src.job_crew --mode service
```

---

## Troubleshooting

### Ollama not responding
Make sure Ollama is running:
```cmd
ollama serve
```

### Chrome profile not found
The bot auto-detects your Chrome profile. If it fails, manually set the path in `config/profile.yaml`:
```yaml
settings:
  browser_profile_path: "C:\\Users\\YourName\\AppData\\Local\\Google\\Chrome\\User Data"
```

### Playwright browser issues
Reinstall browsers:
```cmd
playwright install --force chromium
```

---

## File Structure

```
personalAgentJobApplier/
├── config/
│   └── profile.yaml          # Your profile data (truth source)
├── src/
│   ├── job_crew.py           # CrewAI orchestration
│   └── scrapers.py           # Portfolio scraping
├── tools/
│   └── bridge.py             # WhatsApp bridge IO
├── bridge/
│   ├── outbox.json           # Messages to send
│   ├── inbox.txt             # User responses
│   └── attachments/          # PDF attachments
├── assets/
│   └── resume.pdf            # Your resume
├── main_daemon.py            # System tray daemon
├── requirements.txt
└── SETUP_GUIDE.md
```
