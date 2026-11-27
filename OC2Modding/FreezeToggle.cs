using UnityEngine;

namespace OC2Modding
{
    // F1 toggles the game's own Main-layer pause without opening the pause menu.
    // The pause is requested under our own owner object, so it does not clear (or get cleared by)
    // pauses requested by the pause menu, tutorials, etc.
    internal static class FreezeToggle
    {
        private static readonly object Owner = new object();
        private static TimeManager pausedOn;   // the manager we paused, so we can always release it

        internal static void Update()
        {
            // Never leave the game stuck: release our pause once the kitchen (and its chefs) is gone.
            if (pausedOn != null && GameObject.FindGameObjectsWithTag("Player").Length == 0)
            {
                Release();
                GameLog.LogMessage("[RL] Left the kitchen, unfrozen.");
            }

            if (!Input.GetKeyDown(KeyCode.F1)) return;
            if (pausedOn != null)
            {
                Release();
                GameLog.LogMessage("[RL] Unfrozen (F1)");
                return;
            }

            if (GameObject.FindGameObjectsWithTag("Player").Length == 0)
            {
                GameLog.LogMessage("[RL] No chefs. Enter a kitchen to freeze.");
                return;
            }
            var manager = GameUtils.RequestManager<TimeManager>();
            if (manager == null)
            {
                GameLog.LogMessage("[RL] TimeManager not found; cannot freeze.");
                return;
            }
            manager.SetPaused(TimeManager.PauseLayer.Main, true, Owner);
            pausedOn = manager;
            GameLog.LogMessage("[RL] Frozen (F1 to resume)");
        }

        private static void Release()
        {
            try
            {
                if (pausedOn != null) pausedOn.SetPaused(TimeManager.PauseLayer.Main, false, Owner);
            }
            catch (System.Exception ex) { OC2Modding.Log.LogError(ex); }   // manager may already be destroyed
            pausedOn = null;
        }
    }
}
