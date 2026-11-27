using System;
using System.IO;
using UnityEngine;

namespace OC2Modding
{
    // F9: one kitchen snapshot. F12: start / stop recording one snapshot per second into a new
    // RL-snapshots/session-<UTC time> folder. Seconds without a kitchen (menus, map, loading) are
    // skipped, so a recording can span several levels. While recording, "● REC n" stays on screen.
    internal static class SnapshotRecorder
    {
        private const float IntervalSeconds = 1f;
        private const int MaxConsecutiveFailures = 5;

        private static string sessionDir;
        private static float nextTime;
        private static int count, skipped, failures;
        private static GUIStyle style;

        internal static bool Recording => sessionDir != null;

        internal static void Update()
        {
            if (Input.GetKeyDown(KeyCode.F9))
            {
                try { KitchenSnapshot.Capture(); }
                catch (Exception ex)
                {
                    OC2Modding.Log.LogError(ex);
                    GameLog.LogMessage("[RL] Snapshot failed. See LogOutput.log for details.");
                }
            }

            if (Input.GetKeyDown(KeyCode.F12))
            {
                if (Recording) Stop("stopped (F12)");
                else Start();
            }

            // Unscaled time: keeps recording at 1/s in real time even while the game is frozen (F1).
            if (!Recording || Time.unscaledTime < nextTime) return;
            nextTime = Time.unscaledTime + IntervalSeconds;
            try
            {
                if (KitchenSnapshot.Capture(sessionDir, quiet: true) != null) count++;
                else skipped++;
                failures = 0;
            }
            catch (Exception ex)
            {
                // Skip a failing second; stop only if it keeps failing, instead of erroring every second.
                failures++;
                if (failures == 1) OC2Modding.Log.LogError(ex);
                if (failures >= MaxConsecutiveFailures)
                    Stop($"failed {failures} times in a row and was stopped. See LogOutput.log for details");
            }
        }

        internal static void OnGUI()
        {
            if (!Recording) return;
            if (style == null)
            {
                style = new GUIStyle(GUI.skin.label) { fontStyle = FontStyle.Bold };
                style.normal.textColor = new Color(1f, 0.25f, 0.25f);
            }
            style.fontSize = Mathf.Max(14, (int)(Screen.height * 0.022f));
            GUI.Label(new Rect(Screen.width * 0.01f, Screen.height * 0.01f, Screen.width * 0.2f, Screen.height * 0.05f),
                $"● REC {count}" + (failures > 0 ? $"  (errors: {failures})" : ""), style);
        }

        private static void Start()
        {
            sessionDir = Path.Combine(KitchenSnapshot.DefaultDirectory, $"session-{DateTime.UtcNow:yyyyMMdd-HHmmss}");
            Directory.CreateDirectory(sessionDir);
            count = skipped = failures = 0;
            nextTime = 0f;   // first snapshot right away
            OC2Modding.Log.LogInfo($"[RL recorder] recording to {sessionDir}");
            GameLog.LogMessage($"[RL] Recording 1 snapshot/s (F12 to stop): {Path.GetFileName(sessionDir)}");
        }

        private static void Stop(string reason)
        {
            OC2Modding.Log.LogInfo($"[RL recorder] {reason}: {count} snapshots, {skipped}s skipped, in {sessionDir}");
            GameLog.LogMessage($"[RL] Recording {reason}: {count} snapshots"
                + (skipped > 0 ? $", {skipped}s outside a kitchen skipped" : "") + $" ({Path.GetFileName(sessionDir)})");
            sessionDir = null;
        }
    }
}
