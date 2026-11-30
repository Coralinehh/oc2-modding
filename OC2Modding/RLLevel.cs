using System;
using System.Reflection;
using HarmonyLib;
using UnityEngine;

namespace OC2Modding
{
    /*
     * RL level control prototype: load a given level / restart the current one without menus.
     *
     *   F7  Sushi 1-2    F8  Sushi 1-3    F9  Rapids 2-1    F10  restart current level
     *
     * Mirrors the game's own buttons:
     *   - world map level select (ServerMapFlow.LoadLevel): set LevelSettings.SceneDirectoryVarientEntry,
     *     then ServerMessenger.LoadLevel(index, players, LoadKitchen, RunKitchen) (save + transition skipped)
     *   - pause menu restart (InGamePauseMenu.OnRestartConfirmed): StopSynchronisation, then load
     * so it works mid-round and on the results screen (skipping it, and its high-score save).
     *
     * The game mode kind (Campaign / Survival) is not touched: it is whatever was picked on the map.
     * The scene variant follows the current local user count (2 users -> *_2P).
     */
    public static class RLLevel
    {
        /* Scene directory indices (= GameUtils.GetLevelID()) of the target levels */
        public const int Sushi_1_2 = 2;
        public const int Sushi_1_3 = 3;
        public const int Rapids_2_1 = 7;

        private static readonly KeyCode[] LevelKeys = { KeyCode.F7, KeyCode.F8, KeyCode.F9 };
        private static readonly int[] LevelIndices = { Sushi_1_2, Sushi_1_3, Rapids_2_1 };
        private const KeyCode RestartKey = KeyCode.F10;

        // internal game types
        private static MethodInfo loadByIndex;
        private static MethodInfo isHost;
        private static MethodInfo isInSession;

        public static void Awake()
        {
            Type messenger = AccessTools.TypeByName("ServerMessenger");
            loadByIndex = AccessTools.Method(messenger, "LoadLevel",
                new[] { typeof(uint), typeof(uint), typeof(GameState), typeof(GameState) });

            Type status = AccessTools.TypeByName("ConnectionStatus");
            isHost = AccessTools.Method(status, "IsHost");
            isInSession = AccessTools.Method(status, "IsInSession");

            if (loadByIndex == null || isHost == null || isInSession == null)
            {
                OC2Modding.Log.LogError("RLLevel: game methods not found, level control disabled");
            }
        }

        public static void Update()
        {
            for (int i = 0; i < LevelKeys.Length; i++)
            {
                if (Input.GetKeyDown(LevelKeys[i]))
                {
                    Load(LevelIndices[i]);
                }
            }
            if (Input.GetKeyDown(RestartKey))
            {
                Restart();
            }
        }

        /* ---------- Public API for the future Python bridge ---------- */

        /* Restart the current kitchen level. Returns false if not in a kitchen or not allowed. */
        public static bool Restart()
        {
            if (UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>() == null)
            {
                GameLog.LogMessage("RL level: not in a kitchen, nothing to restart");
                return false;
            }
            return Load(GameUtils.GetLevelID());
        }

        /* Load the scene directory entry at levelIndex, variant for the current user count. */
        public static bool Load(int levelIndex)
        {
            if (loadByIndex == null || isHost == null || isInSession == null)
            {
                return false;
            }
            if (LoadingScreenFlow.IsLoading)
            {
                GameLog.LogMessage("RL level: already loading");
                return false;
            }
            if (!(bool)isHost.Invoke(null, null) && (bool)isInSession.Invoke(null, null))
            {
                GameLog.LogMessage("RL level: only the host can load levels");
                return false;
            }

            GameSession session = GameUtils.GetGameSession();
            if (session == null || session.Progress == null)
            {
                GameLog.LogMessage("RL level: no game session (start a game first)");
                return false;
            }

            SceneDirectoryData directory = session.Progress.GetSceneDirectory();
            if (directory == null || levelIndex < 0 || levelIndex >= directory.Scenes.Length)
            {
                GameLog.LogMessage($"RL level: no level {levelIndex} in this game");
                return false;
            }

            int players = OC2Helpers.GetCurrentPlayerCount();
            SceneDirectoryData.PerPlayerCountDirectoryEntry variant = directory.Scenes[levelIndex].GetSceneVarient(players);
            if (variant == null || string.IsNullOrEmpty(variant.SceneName))
            {
                GameLog.LogMessage($"RL level: level {levelIndex} has no {players}-player variant");
                return false;
            }

            // Inside a kitchen, tear down entity sync first like the pause menu restart does
            if (UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>() != null)
            {
                GameUtils.RequireManager<MultiplayerController>().StopSynchronisation();
            }

            if (session.LevelSettings == null)
            {
                session.LevelSettings = new GameSession.GameLevelSettings();
            }
            session.LevelSettings.SceneDirectoryVarientEntry = variant;

            loadByIndex.Invoke(null, new object[] { (uint)levelIndex, (uint)players, GameState.LoadKitchen, GameState.RunKitchen });
            GameLog.LogMessage($"RL level: loading {variant.SceneName} (level {levelIndex}, {players}P, {session.GameModeKind})");
            return true;
        }
    }
}
