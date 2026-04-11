# test_all.py
"""
Run: python test_all.py
Every line must show ✅ 200 before submitting.
"""
import requests, json, time

BASE = "http://localhost:7860"
passed = 0
failed = 0

def check(label: str, r: requests.Response, expected: int = 200):
    global passed, failed
    ok = r.status_code == expected
    icon = "✅" if ok else "❌"
    print(f"{icon} [{r.status_code}] {label}")
    if not ok:
        try:
            print(f"      {json.dumps(r.json(), indent=2)[:400]}")
        except Exception:
            print(f"      {r.text[:400]}")
        failed += 1
    else:
        passed += 1
    return r

print("=" * 55)
print("Hospital OPD — Full endpoint test")
print("=" * 55)

# ── System endpoints ──────────────────────────────────────
check("GET  /health",   requests.get(f"{BASE}/health"))
check("GET  /",         requests.get(f"{BASE}/"))
check("GET  /tasks",    requests.get(f"{BASE}/tasks"))
check("GET  /sessions", requests.get(f"{BASE}/sessions"))
check("GET  /demo",     requests.get(f"{BASE}/demo"))

# ── Reset all 3 tasks ─────────────────────────────────────
sessions = {}
for task_id in ["opd_easy", "opd_medium", "opd_hard"]:
    r = check(f"POST /reset ({task_id})",
              requests.post(f"{BASE}/reset", json={"task_id": task_id, "seed": 42}))
    if r.status_code == 200:
        sessions[task_id] = r.json()["session_id"]
        print(f"      session_id = {sessions[task_id]}")

# ── State for each session ────────────────────────────────
for task_id, sid in sessions.items():
    check(f"GET  /state  ({task_id})",
          requests.get(f"{BASE}/state", params={"session_id": sid}))

# ── Step: NOOP ────────────────────────────────────────────
for task_id, sid in sessions.items():
    check(f"POST /step  NOOP ({task_id})",
          requests.post(f"{BASE}/step",
                        json={"session_id": sid,
                              "patient_id": "NOOP",
                              "doctor_id":  "NOOP"}))

# ── Step: real assignment ─────────────────────────────────
for task_id, sid in list(sessions.items()):
    state_r = requests.get(f"{BASE}/state", params={"session_id": sid})
    if state_r.status_code != 200:
        continue
    st = state_r.json()
    waiting = st.get("waiting_patients", [])
    doctors = st.get("doctors", [])
    free    = [d for d in doctors if d.get("is_free", False)]
    if waiting and free:
        pid = waiting[0]["patient_id"]
        did = free[0]["doctor_id"]
        check(f"POST /step  {pid}->{did} ({task_id})",
              requests.post(f"{BASE}/step",
                            json={"session_id": sid,
                                  "patient_id": pid,
                                  "doctor_id":  did}))

# ── Delete sessions ───────────────────────────────────────
for task_id, sid in sessions.items():
    check(f"DELETE /sessions/{sid[:20]}...",
          requests.delete(f"{BASE}/sessions/{sid}"))

# ── Invalid inputs (should return 4xx, not 500) ───────────
check("POST /reset  (bad task_id) → 422",
      requests.post(f"{BASE}/reset", json={"task_id": "nonexistent"}),
      expected=422)
check("POST /step   (bad session) → 404",
      requests.post(f"{BASE}/step",
                    json={"session_id": "fake_session",
                          "patient_id": "P001",
                          "doctor_id":  "D1"}),
      expected=404)
check("GET  /state  (bad session) → 404",
      requests.get(f"{BASE}/state", params={"session_id": "fake"}),
      expected=404)

# ── Summary ───────────────────────────────────────────────
print("=" * 55)
print(f"Results: {passed} passed, {failed} failed")
if failed == 0:
    print("ALL PASS — ready to push to HuggingFace ✅")
else:
    print("FAILURES DETECTED — fix before pushing ❌")
print("=" * 55)