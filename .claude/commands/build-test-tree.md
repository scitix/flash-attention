Run the FA3 tree attention build-test cycle. This is an automated development loop:

1. If code was just edited, compile the CUDA kernel using the minimal build config (~3-5 min)
2. Run the forward correctness tests (bf16 only, since fp16 is disabled in build)
3. Analyze any failures — check max_diff, identify which topology/seqlen failed
4. If tests fail, diagnose the root cause, fix the code, and repeat from step 1
5. If only .py files changed (no .h/.hpp/.cpp), skip compilation and go straight to tests

Execute the build-test loop by running:
```
cd /mnt/yhuai/flash-attention/hopper && bash build_test_tree.sh
```

For test-only (no rebuild needed if only Python changed):
```
cd /mnt/yhuai/flash-attention/hopper && bash build_test_tree.sh --test-only
```

For a specific test case:
```
cd /mnt/yhuai/flash-attention/hopper && bash build_test_tree.sh --test-only -k "128-single_node-dtype1"
```

When analyzing test failures:
- max_diff > 0.1 usually means a structural bug (wrong tile size, wrong mask logic)
- max_diff ~ 0.005-0.01 is expected for bf16
- Check if failure is topology-specific or universal

Keep iterating until all bf16 tests pass. Report the final test results to the user.
