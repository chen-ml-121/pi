# RTC policy server

This repository supports Real-Time Chunking (RTC) for JAX PI0/PI0.5
flow-matching policies. RTC is inference-only and does not require retraining.

Start a server with a trained checkpoint:

```bash
python scripts/serve_policy.py \
  --port=8000 \
  --rtc \
  --rtc-execution-horizon=10 \
  --rtc-max-guidance-weight=10 \
  --rtc-schedule=exp \
  policy:checkpoint \
  --policy.config=pi05_franka_dual_lora \
  --policy.dir=checkpoints/pi05_franka_dual_lora/pi05_franka_dual_lora_8.20_bs32_8gpu_best/2000
```

The first request has no previous chunk and performs normal inference:

```python
request["_rtc"] = {"inference_delay": 0}
first_chunk = client.infer(request)["actions"]
```

For each subsequent asynchronous inference, snapshot the unexecuted suffix of
the old chunk at the instant inference starts. Send that physical, unnormalized
action sequence together with the measured inference delay:

```python
old_chunk_left_over = action_queue.get_left_over()
inference_start_index = action_queue.index
result = client.infer(
    {
        **observation,
        "_rtc": {
            "previous_actions": old_chunk_left_over,
            "inference_delay": measured_delay_steps,
        },
    }
)
new_chunk = result["actions"]
real_delay = action_queue.index - inference_start_index
action_queue.replace(new_chunk[real_delay:])
```

`previous_actions` must be aligned to the instant inference starts, not the
entire original chunk. The server normalizes and pads it using the checkpoint's
training transforms before applying guidance, then unnormalizes the generated
actions normally.

For the Franka dual-arm policy the control rate is 30 Hz, prediction horizon is
50, and the returned action shape is `(50, 16)`. Convert measured latency to
steps using `ceil(latency_seconds * 30)`. The server enforces:

```text
0 <= inference_delay <= execution_horizon <= action_horizon - inference_delay
```

RTC adds a vector-Jacobian product at each denoising step. Measure its warmed-up
latency before choosing the execution horizon. Always reset the client-side
action queue between robot episodes.
