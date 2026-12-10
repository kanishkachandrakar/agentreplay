# Recording the backup demo

A screen recording of the real demo, to play if the live demo fails: task **575 in full mode**
(code repair), then task **643 in fast mode** (format fix), about 4 minutes in all. It is the same
setup as the live demo ([README: Demo setup](../README.md#demo-setup)): Ollama 0.40.16 with the
frozen models on a Colab T4, the Streamlit page on the Mac. Timings below are from the dry run of
2026-12-03 ([demo_latency.md](demo_latency.md)): 575 full 132.7 s, 643 fast about 54 s.

## Before recording (about 35 minutes, mostly waiting)
1. Open `notebooks/demo_server.ipynb` in Colab with a T4 GPU and run steps 1–4: install Ollama,
   pull both models, check the frozen IDs, open the ngrok tunnel, warm both models up. The first
   load takes minutes; start at least 30 minutes ahead.
2. On the Mac, from the repo root:
   ```
   source .venv/bin/activate
   export OLLAMA_HOST=<the URL the notebook printed>
   python -m demo.backend 575 --mode fast        # a check run; it should end recovered
   streamlit run demo/app.py
   ```
3. In the browser: the sidebar's Ollama box is green and shows both frozen IDs. Press **Warm up**
   once, and leave **Keep warm** on. Close other tabs and notifications (macOS: Focus → Do Not Disturb). Zoom the page so the
   whole width fits (Cmd + or Cmd −); 1920×1080 or the laptop's own resolution is fine.
4. Do one untimed practice run of 643 in fast mode, then reload the page so the recording starts
   clean. The sidebar still shows "Last warm-up HH:MM" (the Streamlit server keeps it). Press
   **Warm up** once more (quick): a run can end on the 8B, and only one model is loaded at a time,
   so this makes the 14B the loaded model when the recording starts.

## Record
macOS: press **Cmd+Shift+5**, choose **Record Selected Portion** around the browser window, and
under **Options** pick the microphone if you narrate (or record silently and narrate live).
Press **Record**, then:

| Time | Do | Say (optional narration) |
|---|---|---|
| 0:00 | Show the page: title, sidebar with the green Ollama box | "This is AgentReplay running live: the 8B worker and the 14B teacher on a Colab T4." |
| 0:10 | Select task **575**, mode **full**, press **Run** | "Task 575 failed in the frozen worker run. Full mode runs all three diagnosers live." |
| 0:15–1:20 | Let the diagnoses and the vote appear; open one diagnosis card | "Each diagnoser names the first faulty step; two of three must agree. Here all three name step 3." |
| 1:20–2:20 | Repair, then the replayed steps | "The teacher rewrites step 3, and the worker replays the run from that step in a clean sandbox." |
| ~2:25 | Verdict: recovered; scroll to the cost line | "The scorer marks the replayed answer correct. The gold answer is shown only after scoring." |
| 2:35 | Select task **643**, mode **fast**, press **Run** | "Fast mode loads the saved diagnoses and runs the repair, replay and check live." |
| 2:40–3:35 | The vote says FINAL; the format fix | "All three say only the final answer's format is wrong, so the teacher rewrites the answer." |
| ~3:40 | Verdict: recovered | "Recovered by a format fix, with no code re-run." |
| 3:50 | Stop (Cmd+Ctrl+Esc, or the stop button in the menu bar) | |

The waits are real: don't speed them up. Cut long silences afterwards instead (QuickTime: open the
file, Edit → Trim).

## After recording
1. Watch it once end to end: both verdicts say recovered, and nothing private is on screen.
2. QuickTime: File → Export As → 1080p, to get a smaller `.mov`; or keep the original.
3. Name it `AgentReplay_backup_demo.mov` and upload it to the team's Drive folder, not to GitHub
   (a 4-minute recording is hundreds of MB). Link it in the speaker notes of slide 6.
4. In Colab: Runtime → Disconnect and delete runtime. The tunnel URL in the sidebar then stops
   working, so it does not matter that it is visible in the video.

If the tunnel fails, the README's Demo setup lists the fallbacks (Cloudflare, then Ollama on the
Mac, where the fast path takes about 4.5 minutes per task).
