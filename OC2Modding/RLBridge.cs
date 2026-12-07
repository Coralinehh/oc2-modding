using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace OC2Modding
{
    /*
     * Lockstep bridge to the Python RL environment (rl/src/oc2rl/env.py).
     *
     * Listens on <RLBridgeAddress>:<RLBridgePort> from OC2Modding.cfg (section [RL], default
     * 127.0.0.1:15777; env vars OC2RL_ADDRESS / OC2RL_PORT override). Use 0.0.0.0 to accept a
     * training machine on the LAN. While a client is connected:
     *   - every frame lasts exactly 1/60 s of game time (Time.captureFramerate), however long it
     *     really takes, with vsync and the frame cap off: game time depends only on frame count,
     *     and the game runs as fast as it can render
     *   - at each step boundary (in LateUpdate, after the frame's game logic) the main thread
     *     sends the state and blocks until the next command: the whole game is frozen while
     *     Python thinks, and nothing is skipped or caught up afterwards
     *
     * Messages both ways: 4-byte little-endian length + UTF-8 JSON.
     *   Python -> game
     *     {"cmd":"reset","level":2}      load level 2 (null: restart current), reply once the round is live
     *     {"cmd":"step","actions":[[dir,j,k,l],...],"frames":6}   set actions, run frames, reply
     *     {"cmd":"state"}                reply with the current state, no time passes
     *     {"cmd":"close"}                disconnect (game back to normal)
     *   game -> Python
     *     {"type":"state","reason":...,"step":n,"frame":f,"time":t,"inRound":b,"done":b,"chefs":n,"snapshot":{...}}
     *     {"type":"error","message":...}
     *
     * Actions take effect from the next frame's input read, so every step has the same one-frame latency.
     */
    public static class RLBridge
    {
        public const int FrameRate = 60;
        private const int DefaultFramesPerStep = 6;
        private const float ResetTimeout = 120f; // real seconds
        private const int MaxMessageBytes = 16 * 1024 * 1024;

        private enum Phase { AwaitCommand, Stepping, WaitingForScene, Resetting }

        /* Accept thread -> main thread hand-off */
        private static readonly object sync = new object();
        private static TcpClient pendingClient;

        private static TcpClient client;
        private static NetworkStream stream;
        private static Phase phase;
        private static int framesLeft;
        private static int stepCount;

        private static int resetOldFlowId;
        private static bool nativeLoadOutstanding;
        private static float resetStart;
        private static float resetLimit;
        private static int? resetLevel;
        private static long lastRequestId;
        private static long? resetId;
        private static bool IsResetPending => phase == Phase.WaitingForScene || phase == Phase.Resetting;

        private static void TraceReset(string stage)
        {
            GameLog.LogMessage($"RL reset: {stage} id={resetId} level={resetLevel} frame={Time.frameCount} loading={LoadingScreenFlow.IsLoading} elapsed={Time.realtimeSinceStartup - resetStart:F3}");
        }

        private static void FailReset(string code, string message)
        {
            TraceReset(code);
            var result = Error(message);
            result["code"] = code;
            result["request_id"] = resetId;
            Send(result);
            phase = Phase.AwaitCommand;
        }

        /* Settings restored on disconnect */
        private static int savedCaptureFramerate;
        private static int savedVSync;
        private static int savedTargetFrameRate;
        private static bool savedRunInBackground;

        public static bool Active
        {
            get { return client != null; }
        }

        public static void Awake()
        {
            // Config file first, env vars override (several instances on one machine share the config)
            string addressText = OC2Config.Config.RLBridgeAddress;
            int port = OC2Config.Config.RLBridgePort;
            string envAddress = Environment.GetEnvironmentVariable("OC2RL_ADDRESS");
            if (!string.IsNullOrEmpty(envAddress))
            {
                addressText = envAddress;
            }
            string envPort = Environment.GetEnvironmentVariable("OC2RL_PORT");
            if (!string.IsNullOrEmpty(envPort) && !int.TryParse(envPort, out port))
            {
                OC2Modding.Log.LogError($"RLBridge: bad OC2RL_PORT '{envPort}', using {OC2Config.Config.RLBridgePort}");
                port = OC2Config.Config.RLBridgePort;
            }

            IPAddress address;
            if (!IPAddress.TryParse(addressText, out address))
            {
                OC2Modding.Log.LogError($"RLBridge: bad address '{addressText}', using 127.0.0.1");
                address = IPAddress.Loopback;
            }

            TcpListener listener;
            try
            {
                listener = new TcpListener(address, port);
                listener.Start();
            }
            catch (Exception e)
            {
                OC2Modding.Log.LogError($"RLBridge: cannot listen on {address}:{port}: {e.Message}");
                return;
            }

            var thread = new Thread(() => AcceptLoop(listener)) { IsBackground = true, Name = "RLBridge accept" };
            thread.Start();
            OC2Modding.Log.LogInfo($"RLBridge listening on {address}:{port}");
        }

        private static void AcceptLoop(TcpListener listener)
        {
            while (true)
            {
                try
                {
                    TcpClient c = listener.AcceptTcpClient();
                    c.NoDelay = true;
                    OC2Modding.Log.LogInfo($"RLBridge: connection from {c.Client.RemoteEndPoint}");
                    lock (sync)
                    {
                        if (pendingClient != null)
                        {
                            pendingClient.Close();
                        }
                        pendingClient = c;
                    }
                }
                catch (Exception e)
                {
                    OC2Modding.Log.LogError($"RLBridge accept failed: {e.Message}");
                    Thread.Sleep(1000);
                }
            }
        }

        /* Called from the plugin's LateUpdate: after this frame's game logic has run */
        public static void LateUpdate()
        {
            // A socket timeout cannot cancel a LoadLevel that Unity has already accepted.
            if (nativeLoadOutstanding && ResetReady())
            {
                nativeLoadOutstanding = false;
                GameLog.LogMessage($"RL reset: native_load_settled frame={Time.frameCount}");
            }
            TakePendingClient();
            if (client == null)
            {
                return;
            }

            try
            {
                if (IsResetPending)
                {
                    if (!PollResetClient()) return;
                    if (Time.realtimeSinceStartup - resetStart >= resetLimit)
                    {
                        FailReset(phase == Phase.WaitingForScene ? "scene_transition_timeout" : "round_ready_timeout", "reset timed out");
                    }
                }
                switch (phase)
                {
                    case Phase.Stepping:
                        if (--framesLeft > 0)
                        {
                            return;
                        }
                        stepCount++;
                        SendState("step");
                        phase = Phase.AwaitCommand;
                        break;

                    case Phase.WaitingForScene:
                        if (nativeLoadOutstanding || LoadingScreenFlow.IsLoading) return;
                        DispatchLoad();
                        if (phase == Phase.Resetting) return;
                        break;

                    case Phase.Resetting:
                        if (!ResetReady()) return;
                        TraceReset("ready");
                        stepCount = 0;
                        SendState("reset");
                        phase = Phase.AwaitCommand;
                        break;
                }

                if (phase == Phase.AwaitCommand)
                {
                    HandleCommands(); // blocks until a command that lets time run
                }
            }
            catch (Exception e)
            {
                OC2Modding.Log.LogWarning($"RLBridge: connection ended ({e.GetType().Name}: {e.Message})");
                Disconnect();
            }
        }

        /* ---------- Commands ---------- */

        private static void HandleCommands()
        {
            while (client != null)
            {
                WaitForMessage();
                JObject msg = Receive();
                string cmd = (string)msg["cmd"];
                switch (cmd)
                {
                    case "step":
                        ApplyActions(msg["actions"] as JArray);
                        int frames = msg["frames"] != null && msg["frames"].Type == JTokenType.Integer ? (int)msg["frames"] : DefaultFramesPerStep;
                        framesLeft = Math.Max(1, frames);
                        phase = Phase.Stepping;
                        return;

                    case "reset":
                        if (StartReset(msg))
                        {
                            return;
                        }
                        break; // error already sent, wait for the next command

                    case "state":
                        SendState("state");
                        break;

                    case "close":
                        Disconnect();
                        return;

                    default:
                        Send(Error($"unknown cmd '{cmd}'"));
                        break;
                }
            }
        }

        private static void ApplyActions(JArray actions)
        {
            if (actions == null)
            {
                return;
            }
            for (int i = 0; i < actions.Count; i++)
            {
                var a = actions[i] as JArray;
                if (a == null || a.Count < 4)
                {
                    continue;
                }
                RLInput.SetAction(i, (int)a[0], (int)a[1] != 0, (int)a[2] != 0, (int)a[3] != 0);
            }
        }

        // AwaitCommand may block at a simulation boundary. Pending reset phases must not.
        private static bool PollResetClient()
        {
            Socket socket = client.Client;
            if (!socket.Poll(0, SelectMode.SelectRead)) return true;
            int available = socket.Available;
            if (available == 0) { Disconnect(); return false; }
            if (available < 4) return true;
            var header = new byte[4];
            if (socket.Receive(header, 0, 4, SocketFlags.Peek) != 4) return true;
            int length = BitConverter.ToInt32(header, 0);
            if (length < 0 || length > MaxMessageBytes) throw new IOException("invalid pending command size");
            if (available < 4 + length) return true;
            JObject msg = Receive();
            string cmd = (string)msg["cmd"];
            if (cmd == "close") { Disconnect(); return false; }
            if (cmd == "reset" && (long?)msg["request_id"] == resetId && (int?)msg["level"] == resetLevel)
            {
                TraceReset("coalesced_duplicate");
                return true; // one logical request, one terminal response
            }
            var error = Error("another command arrived before reset finished");
            error["code"] = "reset_busy";
            error["request_id"] = msg["request_id"];
            Send(error);
            return true;
        }

        private static bool StartReset(JObject msg)
        {
            long? id = (long?)msg["request_id"];
            if (id.HasValue && id.Value <= lastRequestId)
            {
                var error = Error("reset request ID already consumed on this connection");
                error["code"] = "duplicate_reset";
                error["request_id"] = id;
                Send(error);
                return false;
            }
            int deadline = (int?)msg["timeout_ms"] ?? (int)(ResetTimeout * 1000);
            if (deadline < 1 || deadline > ResetTimeout * 1000)
            {
                var error = Error("invalid reset deadline");
                error["code"] = "invalid_reset_deadline";
                Send(error);
                return false;
            }
            if (id.HasValue) lastRequestId = id.Value;
            resetId = id;
            resetLimit = deadline / 1000f;
            resetLevel = (int?)msg["level"];
            resetStart = Time.realtimeSinceStartup;
            RLInput.ClearAll();
            phase = Phase.WaitingForScene;
            TraceReset(nativeLoadOutstanding ? "waiting_prior_dispatch" : LoadingScreenFlow.IsLoading ? "waiting_existing_load" : "accepted");
            return true;
        }

        private static void DispatchLoad()
        {
            var flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            resetOldFlowId = flow != null ? flow.GetInstanceID() : 0;
            phase = Phase.Resetting;
            TraceReset("dispatch");
            if (!(resetLevel.HasValue ? RLLevel.Load(resetLevel.Value) : RLLevel.Restart()))
                FailReset("level_load_refused", "level load refused (see the in-game log)");
            else nativeLoadOutstanding = true;
        }

        /* The new level's round is running and every local chef has merged inputs */
        private static bool ResetReady()
        {
            if (LoadingScreenFlow.IsLoading)
            {
                return false;
            }
            ServerKitchenFlowControllerBase flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            return flow != null
                && flow.GetInstanceID() != resetOldFlowId
                && flow.InRound
                && RLInput.ChefsInOrder().Count >= OC2Helpers.GetCurrentPlayerCount();
        }

        /* ---------- Messages ---------- */

        private static void SendState(string reason)
        {
            ServerKitchenFlowControllerBase flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            bool inRound = flow != null && flow.InRound;
            Send(new Dictionary<string, object>
            {
                { "type", "state" },
                { "reason", reason },
                { "step", stepCount },
                { "frame", Time.frameCount },
                { "time", Time.time },
                { "inRound", inRound },
                { "done", !inRound },
                { "chefs", RLInput.ChefsInOrder().Count },
                { "snapshot", StateSnapshot.Build() },
            });
        }

        private static Dictionary<string, object> Error(string message)
        {
            OC2Modding.Log.LogWarning($"RLBridge: {message}");
            return new Dictionary<string, object> { { "type", "error" }, { "message", message } };
        }

        private static void Send(object obj)
        {
            byte[] body = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(obj, Formatting.None));
            byte[] header = BitConverter.GetBytes(body.Length); // little-endian on x86/x64
            stream.Write(header, 0, 4);
            stream.Write(body, 0, body.Length);
        }

        /*
         * Block until the client sends something (or closes), but give up on it if a new client
         * is waiting: a dead network link (cable pulled, trainer machine crashed) never closes
         * the socket, and the trainer reconnecting must not leave the game blocked on it forever.
         */
        private static void WaitForMessage()
        {
            while (!client.Client.Poll(500000, SelectMode.SelectRead)) // 0.5 s
            {
                lock (sync)
                {
                    if (pendingClient != null)
                    {
                        throw new IOException("superseded by a new connection");
                    }
                }
            }
        }

        private static JObject Receive()
        {
            int length = BitConverter.ToInt32(ReadExact(4), 0);
            if (length < 0 || length > MaxMessageBytes)
            {
                throw new IOException($"bad message length {length}");
            }
            return JObject.Parse(Encoding.UTF8.GetString(ReadExact(length)));
        }

        private static byte[] ReadExact(int count)
        {
            var buffer = new byte[count];
            int read = 0;
            while (read < count)
            {
                int n = stream.Read(buffer, read, count - read); // blocks the main thread: lockstep
                if (n <= 0)
                {
                    throw new IOException("client closed the connection");
                }
                read += n;
            }
            return buffer;
        }

        /* ---------- Connection ---------- */

        private static void TakePendingClient()
        {
            TcpClient c;
            lock (sync)
            {
                c = pendingClient;
                pendingClient = null;
            }
            if (c == null)
            {
                return;
            }
            if (client != null)
            {
                Disconnect();
            }

            // The recorder drives the same inputs and frame timing: end it (restoring its settings)
            // before saving the settings this connection will restore on disconnect
            RLRecorder.StopFor("bridge");

            lastRequestId = 0;
            client = c;
            stream = c.GetStream();
            phase = Phase.AwaitCommand;
            stepCount = 0;

            savedCaptureFramerate = Time.captureFramerate;
            savedVSync = QualitySettings.vSyncCount;
            savedTargetFrameRate = Application.targetFrameRate;
            savedRunInBackground = Application.runInBackground;
            Time.captureFramerate = FrameRate;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = -1;
            Application.runInBackground = true;

            GameLog.LogMessage("RL bridge: Python connected, lockstep ON");
        }

        private static void Disconnect()
        {
            if (client == null)
            {
                return;
            }
            try
            {
                client.Close();
            }
            catch (Exception)
            {
            }
            if (IsResetPending) TraceReset("disconnect");
            phase = Phase.AwaitCommand;
            resetId = null;
            resetLevel = null;
            client = null;
            stream = null;

            RLInput.ClearAll();
            Time.captureFramerate = savedCaptureFramerate;
            QualitySettings.vSyncCount = savedVSync;
            Application.targetFrameRate = savedTargetFrameRate;
            Application.runInBackground = savedRunInBackground;

            GameLog.LogMessage("RL bridge: disconnected, lockstep OFF");
        }
    }
}
