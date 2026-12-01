using System;
using System.IO;
using System.Reflection;
using HarmonyLib;

namespace OC2Modding
{
    /*
     * Fixed save folder for the Epic version (OC2Modding.cfg [RL] RLSaveDirectory, env var
     * OC2RL_SAVE_DIR overrides).
     *
     * EpicSaveManager.GetUserSaveDirectory() picks <persistentDataPath>/<Epic account ID>/ when the
     * game signed in to Epic (launched from the Epic launcher, which passes a one-time exchange code)
     * and <persistentDataPath>/offline/ otherwise (Overcooked2.exe started directly, e.g. extra
     * instances for RL training). Setting a folder name makes every launch use the same folder.
     *
     * The folder is not the only difference: GlobalSave encrypts every save with a key derived from
     * GetUniqueId() = the -sguid:<value> command line argument, else ((object)UserId).ToString() when
     * signed in to Epic, else SystemInfo.deviceUniqueIdentifier. EpicAccountId does not override
     * ToString(), so when signed in the key is the type name "Epic.OnlineServices.EpicAccountId" for
     * every account (verified by decrypting real saves). Saves copied from the account folder only
     * load in a direct launch started with -sguid:Epic.OnlineServices.EpicAccountId
     * (rl/scripts/launch_games.ps1 adds it); otherwise the game reports them as corrupted.
     *
     * EpicSaveManager only exists in the Epic build, so it is looked up by name and patched by hand:
     * nothing happens on Steam.
     */
    public static class RLSaveDirectory
    {
        private static string folder;

        public static void Awake()
        {
            string name = Environment.GetEnvironmentVariable("OC2RL_SAVE_DIR");
            if (string.IsNullOrEmpty(name))
            {
                name = OC2Config.Config.RLSaveDirectory;
            }
            if (string.IsNullOrEmpty(name))
            {
                return; // vanilla
            }
            if (name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || name == "." || name == "..")
            {
                OC2Modding.Log.LogError($"RLSaveDirectory: '{name}' is not a plain folder name, ignored");
                return;
            }

            MethodInfo target = AccessTools.Method(AccessTools.TypeByName("EpicSaveManager"), "GetUserSaveDirectory");
            if (target == null)
            {
                OC2Modding.Log.LogWarning("RLSaveDirectory: EpicSaveManager.GetUserSaveDirectory not found (not the Epic version?), ignored");
                return;
            }

            folder = name;
            new Harmony("com.github.toasterparty.oc2modding.rlsavedirectory").Patch(
                target, prefix: new HarmonyMethod(typeof(RLSaveDirectory), nameof(GetUserSaveDirectory_Prefix)));
            OC2Modding.Log.LogInfo($"RLSaveDirectory: saving to '{folder}' regardless of Epic sign-in");
        }

        private static bool GetUserSaveDirectory_Prefix(ref string __result)
        {
            __result = folder;
            return false;
        }
    }
}
