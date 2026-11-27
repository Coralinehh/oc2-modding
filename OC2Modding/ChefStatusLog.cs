using UnityEngine;

namespace OC2Modding
{
    // F10 toggles a running log of every chef's cell, position and held item in the in-game mod log.
    // Throttled and de-duplicated: at most one line per interval, and only when something changed.
    internal static class ChefStatusLog
    {
        private const float IntervalSeconds = 0.5f;
        private static bool enabled;
        private static float nextTime;
        private static string last;

        internal static void Update()
        {
            if (Input.GetKeyDown(KeyCode.F10))
            {
                enabled = !enabled;
                last = null;
                nextTime = 0f;
                GameLog.LogMessage($"[RL] Chef status log {(enabled ? "ON" : "OFF")} (F10)");
            }
            if (!enabled || Time.unscaledTime < nextTime) return;
            nextTime = Time.unscaledTime + IntervalSeconds;

            string line;
            try { line = KitchenSnapshot.ChefStatus(); }
            catch (System.Exception ex)
            {
                // Stop instead of throwing (and logging) every interval.
                enabled = false;
                OC2Modding.Log.LogError(ex);
                GameLog.LogMessage("[RL] Chef status log failed and was turned off. See LogOutput.log for details.");
                return;
            }
            if (line == null || line == last) return;
            last = line;
            GameLog.LogMessage("[RL chefs] " + line);
        }
    }
}
