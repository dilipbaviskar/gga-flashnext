#!/usr/bin/env bash
# Retry pushing the gemma-bnb spike kernel until a GPU session slot frees.
LOG="/mnt/e/Workspace/python-ws/gga_workspace/kaggle/p3-spike-gemma-bnb-drex_push/push_retry.log"
DEADLINE=$(( $(date +%s) + 6 * 3600 ))

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    echo "=== $(date -Is) attempting push ===" >> "$LOG"
    out=$(powershell.exe -NoProfile -Command "& 'D:\\tools\\Python\\3_13_9\\Scripts\\kaggle.exe' kernels push -p 'E:\\Workspace\\python-ws\\gga_workspace\\kaggle\\p3-spike-gemma-bnb-drex_push'" 2>&1)
    echo "$out" >> "$LOG"
    if echo "$out" | grep -q "successfully pushed"; then
        echo "PUSH SUCCEEDED" >> "$LOG"
        exit 0
    fi
    sleep 300
done
echo "GAVE UP after 6h" >> "$LOG"
exit 1
