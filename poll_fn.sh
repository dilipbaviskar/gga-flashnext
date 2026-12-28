#!/bin/bash
while true; do
  s=KernelWorkerStatus.RUNNING
  echo "12:49:48 " >> kernels/fn-fork_push/poll.log
  case "" in
    *COMPLETE*|*ERROR*|*CANCEL*) echo "12:49:48 DONE " >> kernels/fn-fork_push/poll.log; break;;
  esac
  sleep 300
done
