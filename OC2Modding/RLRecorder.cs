using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Threading;
using Newtonsoft.Json;
using UnityEngine;

namespace OC2Modding
{
    /*
     * Human play recorder (doc/rl_recording.zh-CN.md). F1 toggles it.
     *
     * While on, every round is recorded as one episode in the same shape as an RL rollout. At
     * each step boundary (every FramesPerStep unpaused frames, in LateUpdate like RLBridge) the
     * state is captured, then each chef's keyboard input latched over the step that just ended
     * is quantized to an RL action (direction 0-8, J, K, L) and applied through RLInput for the
     * next step. The keyboard half of the merged inputs is muted meanwhile, so the recorded
     * action is exactly what the game executed.
     *
     * Quantization over one step: a button counts as held if it was down on any frame (short taps
     * are not lost); the direction is the one held for the most frames (ties: the latest).
     *
     * Timing matches the bridge: Time.captureFramerate = 60 makes every frame 1/60 s of game
     * time, and targetFrameRate = 60 keeps it real time for the player (a machine that cannot
     * keep up plays in slow motion; the data stays exact).
     *
     * Output: <persistentDataPath>/OC2Modding/recordings/<start time>_level<id>/
     *   meta.json        level, settings, how the episode ended
     *   steps.jsonl.gz   one JSON line per step boundary (steps.jsonl if gzip is unavailable):
     *                    {"step":n,"frames":f,"frame":F,"time":t,"actions":[[dir,j,k,l],...]|null,"snapshot":{...}}
     *                    "frames" counts unpaused frames since the episode started (always +6 per
     *                    line). "actions" runs from this state to the next line's; it is null on
     *                    the terminal line written when the round ends (meta "end": "done").
     */
    public static class RLRecorder
    {
        private const KeyCode ToggleKey = KeyCode.F1;
        public const int FramesPerStep = 6;
        private const int FrameRate = 60;
        private const float StickDeadZone = 0.3f;

        /* Stick sector (0 = right, counter-clockwise in 45 degree steps) -> doc 8.2 direction */
        private static readonly int[] SectorToDirection = { 3, 2, 1, 8, 7, 6, 5, 4 };

        /* One chef's input over the current step */
        private class Latch
        {
            public bool J, K, L;
            public readonly int[] DirFrames = new int[9];
            public int LastDir;

            public void Add(int dir, bool j, bool k, bool l)
            {
                DirFrames[dir]++;
                LastDir = dir;
                J |= j; K |= k; L |= l;
            }

            public int Direction()
            {
                int best = LastDir;
                for (int d = 0; d < DirFrames.Length; d++)
                {
                    if (DirFrames[d] > DirFrames[best])
                    {
                        best = d;
                    }
                }
                return best;
            }
        }

        private class Episode
        {
            public ServerKitchenFlowControllerBase Flow;
            public string Dir;
            public Dictionary<string, object> Meta;
            public Writer Writer;
            public Latch[] Latches;
            public int Lines;
            public int Frames;      // unpaused frames since the episode started
            public int FrameInStep;
        }

        private static bool on;
        private static Episode episode;
        private static int doneFlowId;   // the round that just ended: wait for a new one
        private static int episodeCount;
        private static int savedCaptureFramerate, savedVSync, savedTargetFrameRate;

        public static bool Recording
        {
            get { return on; }
        }

        private static string Root
        {
            get { return Application.persistentDataPath + "/OC2Modding/recordings"; }
        }

        /* ---------- Plugin hooks ---------- */

        public static void Update()
        {
            if (!Input.GetKeyDown(ToggleKey))
            {
                return;
            }
            if (on)
            {
                StopFor("stopped");
            }
            else
            {
                Start();
            }
        }

        public static void LateUpdate()
        {
            if (!on)
            {
                return;
            }

            try
            {
                if (episode == null)
                {
                    TryBeginEpisode();
                }
                else
                {
                    Advance();
                }
            }
            catch (Exception e)
            {
                OC2Modding.Log.LogError($"RLRecorder failed, recording stopped:\n{e}");
                GameLog.LogMessage("Recording failed, see BepInEx log");
                StopFor("error");
            }
        }

        /* Finish the current episode and wait (briefly) for the files to be written */
        public static void Shutdown()
        {
            StopFor("quit");
            if (writerThread != null)
            {
                jobs.CompleteAdding();
                writerThread.Join(5000);
            }
        }

        /* Turn recording off if it is on; reason goes into the current episode's meta.json */
        public static void StopFor(string reason)
        {
            if (!on)
            {
                return;
            }
            if (episode != null)
            {
                EndEpisode(reason);
            }
            on = false;
            Time.captureFramerate = savedCaptureFramerate;
            QualitySettings.vSyncCount = savedVSync;
            Application.targetFrameRate = savedTargetFrameRate;
            GameLog.LogMessage($"Recording OFF ({reason}): {episodeCount} episode(s) saved");
        }

        /* ---------- On-screen indicator (top-left; FPS and RNG use the top-right) ---------- */

        private static Texture2D dot;
        private static GUIStyle labelStyle;

        /* Recording a round: blinking red dot. On but waiting for a round: steady grey dot. */
        public static void OnGUI()
        {
            if (!on || Event.current.type != EventType.Repaint)
            {
                return;
            }

            float size = Mathf.Max(12f, Screen.height * 0.03f);
            float margin = size * 0.5f;
            if (dot == null)
            {
                dot = MakeDot(64);
            }
            if (labelStyle == null || labelStyle.fontSize != (int)size)
            {
                labelStyle = new GUIStyle { fontSize = (int)size, alignment = TextAnchor.MiddleLeft };
            }

            bool live = episode != null;
            Color saved = GUI.color;
            GUI.color = live
                ? new Color(0.9f, 0.1f, 0.1f, Mathf.Repeat(Time.realtimeSinceStartup, 1f) < 0.6f ? 1f : 0.3f)
                : new Color(0.7f, 0.7f, 0.7f, 0.8f);
            GUI.DrawTexture(new Rect(margin, margin, size, size), dot);
            GUI.color = saved;

            string text = live
                ? $"REC #{episodeCount + 1}  {episode.Frames / (float)FrameRate:F1}s"
                : "REC  waiting for a round";
            var rect = new Rect(margin * 2f + size, margin, Screen.width, size);
            labelStyle.normal.textColor = new Color(0f, 0f, 0f, 0.8f); // shadow, readable on any background
            GUI.Label(new Rect(rect.x + 2f, rect.y + 2f, rect.width, rect.height), text, labelStyle);
            labelStyle.normal.textColor = Color.white;
            GUI.Label(rect, text, labelStyle);
        }

        /* White disc with a one-pixel soft edge, tinted through GUI.color */
        private static Texture2D MakeDot(int n)
        {
            var texture = new Texture2D(n, n, TextureFormat.ARGB32, false)
            {
                filterMode = FilterMode.Bilinear,
                hideFlags = HideFlags.HideAndDontSave,
            };
            float r = n / 2f;
            var pixels = new Color[n * n];
            for (int y = 0; y < n; y++)
            {
                for (int x = 0; x < n; x++)
                {
                    float dx = x + 0.5f - r, dy = y + 0.5f - r;
                    pixels[y * n + x] = new Color(1f, 1f, 1f, Mathf.Clamp01(r - Mathf.Sqrt(dx * dx + dy * dy)));
                }
            }
            texture.SetPixels(pixels);
            texture.Apply();
            return texture;
        }

        /* ---------- On / off ---------- */

        private static void Start()
        {
            if (RLBridge.Active)
            {
                GameLog.LogMessage("Recording refused: the RL bridge is connected");
                return;
            }

            on = true;
            episodeCount = 0;
            doneFlowId = 0;
            savedCaptureFramerate = Time.captureFramerate;
            savedVSync = QualitySettings.vSyncCount;
            savedTargetFrameRate = Application.targetFrameRate;
            Time.captureFramerate = FrameRate;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = FrameRate;

            GameLog.LogMessage("Recording ON (F1 to stop): records every live round");
            OC2Modding.Log.LogInfo($"Recordings go to '{Root}'");
        }

        /* ---------- Episodes ---------- */

        private static bool Paused()
        {
            return T17InGameFlow.Instance != null && T17InGameFlow.Instance.IsPauseMenuOpen();
        }

        private static void TryBeginEpisode()
        {
            if (LoadingScreenFlow.IsLoading || Paused())
            {
                return;
            }
            ServerKitchenFlowControllerBase flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            if (flow == null || !flow.InRound || flow.GetInstanceID() == doneFlowId)
            {
                return;
            }
            int chefs = RLInput.ChefsInOrder().Count;
            if (chefs == 0 || chefs < OC2Helpers.GetCurrentPlayerCount())
            {
                return; // merged inputs not wired yet
            }

            string name = DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + "_level" + GameUtils.GetLevelID();
            var ep = new Episode
            {
                Flow = flow,
                Dir = Path.Combine(Root, name),
                Writer = new Writer(),
                Latches = new Latch[chefs],
                Meta = new Dictionary<string, object>
                {
                    { "format", 1 },
                    { "source", "human" },
                    { "startedAt", DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff") },
                    { "framesPerStep", FramesPerStep },
                    { "frameRate", FrameRate },
                    { "inputMode", "quantized" },
                    { "chefs", chefs },
                    { "end", null },
                },
            };
            for (int i = 0; i < chefs; i++)
            {
                ep.Latches[i] = new Latch();
            }
            episode = ep;
            RLInput.HumanMuted = true;

            Writer writer = ep.Writer;
            string dir = ep.Dir;
            Enqueue(() => writer.Open(dir));

            // The first boundary is this frame: its action is the input of this one frame
            LatchInput();
            Boundary();
        }

        private static void Advance()
        {
            if (LoadingScreenFlow.IsLoading || episode.Flow == null)
            {
                EndEpisode("left"); // restart, level change, back to the map
                return;
            }
            if (Paused())
            {
                return; // game time is frozen: no frames, no input
            }

            LatchInput();
            episode.Frames++;
            if (++episode.FrameInStep < FramesPerStep)
            {
                return;
            }
            episode.FrameInStep = 0;
            Boundary();
        }

        /* Write this state; at a live state also turn the latched input into the next action */
        private static void Boundary()
        {
            Dictionary<string, object> snapshot = StateSnapshot.Build();
            if (snapshot == null)
            {
                EndEpisode("left");
                return;
            }

            if (episode.Lines == 0)
            {
                episode.Meta["level"] = snapshot["level"];
                WriteMeta(episode); // provisional, so a crash still leaves the level info
            }

            bool live = episode.Flow.InRound;
            List<int[]> actions = live ? TakeActions() : null;
            WriteLine(snapshot, actions);

            if (!live)
            {
                doneFlowId = episode.Flow.GetInstanceID();
                EndEpisode("done");
            }
        }

        private static void LatchInput()
        {
            var chefs = RLInput.ChefsInOrder();
            for (int i = 0; i < chefs.Count && i < episode.Latches.Length; i++)
            {
                RLInput.ChefInput input = chefs[i].Value;
                episode.Latches[i].Add(
                    Quantize(input.MoveX.HumanValue(), input.MoveY.HumanValue()),
                    input.Pickup.HumanIsDown(),
                    input.Use.HumanIsDown(),
                    input.Dash.HumanIsDown());
            }
        }

        private static List<int[]> TakeActions()
        {
            var actions = new List<int[]>();
            for (int i = 0; i < episode.Latches.Length; i++)
            {
                Latch latch = episode.Latches[i];
                int dir = latch.Direction();
                RLInput.SetAction(i, dir, latch.J, latch.K, latch.L);
                actions.Add(new[] { dir, latch.J ? 1 : 0, latch.K ? 1 : 0, latch.L ? 1 : 0 });
                episode.Latches[i] = new Latch();
            }
            return actions;
        }

        /* Stick (x, y), y = +1 is screen down -> doc 8.2 direction; keyboard values map exactly */
        private static int Quantize(float x, float y)
        {
            if (x * x + y * y < StickDeadZone * StickDeadZone)
            {
                return 0;
            }
            float degrees = Mathf.Atan2(-y, x) * Mathf.Rad2Deg; // 0 = right, 90 = up
            int sector = Mathf.RoundToInt(degrees / 45f);
            return SectorToDirection[((sector % 8) + 8) % 8];
        }

        private static void EndEpisode(string reason)
        {
            Episode ep = episode;
            episode = null;
            RLInput.HumanMuted = false;
            RLInput.ClearAll();

            ep.Meta["end"] = reason;
            ep.Meta["terminal"] = reason == "done";
            ep.Meta["lines"] = ep.Lines;
            ep.Meta["transitions"] = Math.Max(0, ep.Lines - 1);
            ep.Meta["endedAt"] = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff");

            Writer writer = ep.Writer;
            Enqueue(() => writer.Close());
            WriteMeta(ep);

            episodeCount++;
            GameLog.LogMessage($"Recorded {Path.GetFileName(ep.Dir)}: {Math.Max(0, ep.Lines - 1)} steps ({reason})");
        }

        /* ---------- Output (serialized here, written on the writer thread) ---------- */

        private static void WriteLine(Dictionary<string, object> snapshot, List<int[]> actions)
        {
            string line = JsonConvert.SerializeObject(new Dictionary<string, object>
            {
                { "step", episode.Lines },
                { "frames", episode.Frames },
                { "frame", Time.frameCount },
                { "time", Time.time },
                { "actions", actions },
                { "snapshot", snapshot },
            }, Formatting.None);
            episode.Lines++;

            Writer writer = episode.Writer;
            Enqueue(() => writer.WriteLine(line));
        }

        private static void WriteMeta(Episode ep)
        {
            var meta = new Dictionary<string, object>(ep.Meta);
            Writer writer = ep.Writer;
            string path = Path.Combine(ep.Dir, "meta.json");
            Enqueue(() =>
            {
                meta["file"] = writer.FileName;
                File.WriteAllText(path, JsonConvert.SerializeObject(meta, Formatting.Indented));
            });
        }

        private static readonly BlockingCollection<Action> jobs = new BlockingCollection<Action>();
        private static Thread writerThread;

        private static void Enqueue(Action job)
        {
            if (jobs.IsAddingCompleted)
            {
                return;
            }
            if (writerThread == null)
            {
                writerThread = new Thread(RunJobs) { IsBackground = true, Name = "RLRecorder writer" };
                writerThread.Start();
            }
            jobs.Add(job);
        }

        private static void RunJobs()
        {
            foreach (Action job in jobs.GetConsumingEnumerable())
            {
                try
                {
                    job();
                }
                catch (Exception e)
                {
                    OC2Modding.Log.LogError($"RLRecorder: write failed: {e}");
                }
            }
        }

        private class Writer
        {
            private StreamWriter text;
            public string FileName;

            public void Open(string dir)
            {
                Directory.CreateDirectory(dir);
                string gzPath = Path.Combine(dir, "steps.jsonl.gz");
                FileStream file = File.Create(gzPath);
                try
                {
                    text = new StreamWriter(new GZipStream(file, CompressionMode.Compress), new UTF8Encoding(false));
                    FileName = "steps.jsonl.gz";
                    return;
                }
                catch (Exception e)
                {
                    // Unity's Mono needs MonoPosixHelper for gzip; fall back to plain text without it
                    OC2Modding.Log.LogWarning($"RLRecorder: gzip unavailable ({e.GetType().Name}: {e.Message}), writing plain JSON lines");
                    file.Dispose();
                    File.Delete(gzPath);
                }
                text = new StreamWriter(File.Create(Path.Combine(dir, "steps.jsonl")), new UTF8Encoding(false));
                FileName = "steps.jsonl";
            }

            public void WriteLine(string line)
            {
                if (text != null)
                {
                    text.Write(line);
                    text.Write('\n');
                }
            }

            public void Close()
            {
                if (text != null)
                {
                    text.Dispose(); // also finishes the gzip stream and closes the file
                    text = null;
                }
            }
        }
    }
}
