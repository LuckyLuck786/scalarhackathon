# test_endpoints.py
import requests, json, time

BASE   = "http://localhost:7860"
passed = 0
failed = 0

def check(label, r, expected=200):
    global passed, failed
    ok = r.status_code == expected
    print(f"{'✅' if ok else '❌'} [{r.status_code}] {label}")
    if not ok:
        try:    print(f"      {json.dumps(r.json(), indent=2)[:300]}")
        except: print(f"      {r.text[:300]}")
        failed += 1
    else:
        passed += 1
    return r

print("=" * 55)
print("Hospital OPD — Full endpoint test")
print("=" * 55)

# System
check("GET  /health",   requests.get(f"{BASE}/health"))
check("GET  /",         requests.get(f"{BASE}/"))
check("GET  /tasks",    requests.get(f"{BASE}/tasks"))
check("GET  /sessions", requests.get(f"{BASE}/sessions"))
check("GET  /demo",     requests.get(f"{BASE}/demo"))

# Reset all 3
sessions = {}
for tid in ["opd_easy", "opd_medium", "opd_hard"]:
    r = check(f"POST /reset ({tid})",
              requests.post(f"{BASE}/reset", json={"task_id": tid, "seed": 42}))
    if r.status_code == 200:
        sid = r.json()["session_id"]
        sessions[tid] = sid
        print(f"      session_id = {sid}")

# State
for tid, sid in sessions.items():
    check(f"GET  /state ({tid})",
          requests.get(f"{BASE}/state", params={"session_id": sid}))

# Step NOOP
for tid, sid in sessions.items():
    check(f"POST /step NOOP ({tid})",
          requests.post(f"{BASE}/step",
                        json={"session_id": sid, "patient_id": "NOOP", "doctor_id": "NOOP"}))

# Step real action
for tid, sid in list(sessions.items()):
    st = requests.get(f"{BASE}/state", params={"session_id": sid})
    if st.status_code != 200: continue
    d  = st.json()
    wp = d.get("waiting_patients", [])
    dr = [x for x in d.get("doctors", []) if x.get("is_free")]
    if wp and dr:
        pid, did = wp[0]["patient_id"], dr[0]["doctor_id"]
        check(f"POST /step {pid}->{did} ({tid})",
              requests.post(f"{BASE}/step",
                            json={"session_id": sid, "patient_id": pid, "doctor_id": did}))

# Sessions list
r = check("GET  /sessions", requests.get(f"{BASE}/sessions"))
if r.status_code == 200:
    live = r.json().get("sessions", [])
    print(f"      active: {live}")

# Delete each live session
for sid in list(sessions.values()):
    # Use full session_id in path
    check(f"DELETE /sessions/{sid}",
          requests.delete(f"{BASE}/sessions/{sid}"))

# Error cases
check("POST /reset bad task → 422",
      requests.post(f"{BASE}/reset", json={"task_id": "bad"}), expected=422)
check("POST /step bad session → 404",
      requests.post(f"{BASE}/step",
                    json={"session_id": "totally_fake_xyz",
                          "patient_id": "P001", "doctor_id": "D1"}),
      expected=404)
check("GET  /state bad session → 404",
      requests.get(f"{BASE}/state", params={"session_id": "fake"}),
      expected=404)
check("DELETE bad session → 404",
      requests.delete(f"{BASE}/sessions/fake_session_xyz"),
      expected=404)

print("=" * 55)
print(f"Results: {passed} passed, {failed} failed")
print("ALL PASS ✅" if failed == 0 else "FAILURES ❌ — fix before pushing")
print("=" * 55)