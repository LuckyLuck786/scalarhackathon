---
title: Hospital OPD Scheduling
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_file: inference.py
pinned: false
---

# 🏥 Hospital OPD Scheduling — OpenEnv

An AI environment where an agent dynamically schedules hospital OPD patients 
to minimize wait times while prioritizing critical cases.

## Problem Statement
In busy Indian hospitals (like those in Bangalore), OPD delays occur due to:
- Inefficient scheduling
- Walk-in emergencies disrupting flow  
- Unequal doctor load distribution

## Environment Overview

### Action Space
```json
{"patient_id": "P001", "doctor_id": "D1"}
```

### Observation Space
```json
{
  "current_time": 45.0,
  "waiting_patients": [...],
  "doctors": [...],
  "queue_length": 5,
  "avg_wait_time": 12.3,
  "critical_patients_waiting": 1
}
```

### Reward Function
- +0.5 to +1.0: Patient seen within acceptable urgency window
- -0.5 to -1.0: Excessive wait time for urgent patients
- Urgency bonuses for critical/high priority cases

## Tasks
| Task | Doctors | Patients | Emergency Rate |
|------|---------|----------|----------------|
| Easy |    4     |    10   |       5%        |
| Medium | 3      |     20  |       15%       |
| Hard |    2     |     30  |       25%       |

## Setup

```bash
pip install -r requirements.txt

export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your_hf_token_here"

python inference.py
```

## Docker
```bash
docker build -t hospital-opd .
docker run -e API_BASE_URL=... -e MODEL_NAME=... -e HF_TOKEN=... hospital-opd
```