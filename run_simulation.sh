#!/bin/bash

echo "🚀 Starting simulation..."

SESSION_ID=$(curl -s -X POST http://localhost:7860/reset \
-H "Content-Type: application/json" \
-d '{"task_id":"opd_easy","seed":0}' | jq -r '.session_id')

echo "Session ID: $SESSION_ID"

for i in {1..20}
do
  echo "Step $i"

  RESPONSE=$(curl -s -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d "{
    \"session_id\": \"$SESSION_ID\",
    \"patient_id\": \"NOOP\",
    \"doctor_id\": \"NOOP\"
  }")

  echo $RESPONSE

  sleep 0.5
done

echo "✅ Simulation finished"
