using System.Collections.Generic;
using System.Linq;
using HarmonyLib;
using UnityEngine;

namespace OC2Modding
{
    // Adds a second, code-driven input to every locally controlled chef, merged with the chef's
    // original input instead of replacing it: a button is down if the human OR the RL side holds it,
    // a stick axis takes whichever of the two has the larger magnitude. While the RL side is idle
    // (released / 0) the chef behaves exactly as before.
    //
    // Installed in PlayerControls.SetControlSchemeData: the game writes a chef's input fields only in
    // ClientInputTransmitter.Setup / ServerInputReceiver.Setup, and both finish by calling it, so every
    // (re)built scheme is wrapped before anything reads it.
    //
    // Intended for local multiplayer (one player per chef). In single player the inactive chef is not
    // "directly under player control", so rotation, aiming etc. will not follow the injected input.
    internal static class RLInput
    {
        public static void Awake()
        {
            Harmony.CreateAndPatchAll(typeof(RLInput));
        }

        [HarmonyPatch(typeof(PlayerControls), nameof(PlayerControls.SetControlSchemeData))]
        [HarmonyPrefix]
        private static void SetControlSchemeData(PlayerControls __instance, PlayerControls.ControlSchemeData __0)
        {
            if (__0 == null) return;
            var provider = __instance.GetComponent<PlayerIDProvider>();
            if (provider != null && !provider.IsLocallyControlled()) return;   // remote chef: driven by the network
            var channel = __instance.GetComponent<RLInputChannel>();
            if (channel == null) channel = __instance.gameObject.AddComponent<RLInputChannel>();
            channel.Wrap(__0, provider);
            OC2Modding.Log.LogInfo($"[RL input] attached to chef #{__instance.gameObject.GetInstanceID()} (player {channel.PlayerId})");
        }

        // Active, locally controlled chefs, ordered by player id. The game also builds chefs for unused
        // player slots (seen in game: 4 chefs wrapped in a 2-player level) and keeps them inactive.
        internal static List<RLInputChannel> Channels =>
            RLInputChannel.All.Where(c => c != null && c.isActiveAndEnabled).OrderBy(c => c.PlayerId).ToList();

        private static bool testKeys;

        // F3 self-test: a fixed input sequence that starts after a delay, so the window can be
        // unfocused first. Times are seconds since the start of the sequence (after the delay).
        private const float SelfTestDelay = 3f;
        private static float selfTestStart = -1f;

        internal static void Update()
        {
            if (Input.GetKeyDown(KeyCode.F2))
            {
                testKeys = !testKeys;
                if (!testKeys) foreach (var c in Channels) c.Release();
                GameLog.LogMessage($"[RL] Input test {(testKeys ? "ON: TFGH move, J pickup, K use, L dash (all chefs)" : "OFF")} (F2)");
            }

            if (Input.GetKeyDown(KeyCode.F3) && selfTestStart < 0f)
            {
                selfTestStart = Time.unscaledTime + SelfTestDelay;
                GameLog.LogMessage($"[RL] Self-test in {SelfTestDelay:F0}s: unfocus the window now (F3)");
            }
            if (selfTestStart >= 0f) { RunSelfTest(); return; }

            if (!testKeys) return;

            float x = (Input.GetKey(KeyCode.H) ? 1f : 0f) - (Input.GetKey(KeyCode.F) ? 1f : 0f);
            float y = (Input.GetKey(KeyCode.G) ? 1f : 0f) - (Input.GetKey(KeyCode.T) ? 1f : 0f);   // y = +1 moves down
            bool pickup = Input.GetKey(KeyCode.J), use = Input.GetKey(KeyCode.K), dash = Input.GetKey(KeyCode.L);
            foreach (var c in Channels) c.Set(x, y, pickup, use, dash);
        }

        // Right 1s, tap pickup, left 1s, tap pickup, tap dash; taps are held 0.1s (several frames).
        private static void RunSelfTest()
        {
            float t = Time.unscaledTime - selfTestStart;
            if (t < 0f) return;
            bool Tap(float at) => t >= at && t < at + 0.1f;
            float x = t < 1f ? 1f : t >= 1.5f && t < 2.5f ? -1f : 0f;
            foreach (var c in Channels) c.Set(x, 0f, Tap(1.1f) || Tap(2.6f), false, Tap(3.1f));
            if (t < 3.5f) return;
            foreach (var c in Channels) c.Release();
            selfTestStart = -1f;
            GameLog.LogMessage($"[RL] Self-test done (window focused: {Application.isFocused})");
        }
    }

    // The RL side of one chef, attached to the chef's GameObject so it is destroyed with the chef.
    internal sealed class RLInputChannel : MonoBehaviour
    {
        internal static readonly HashSet<RLInputChannel> All = new HashSet<RLInputChannel>();

        private PlayerIDProvider provider;
        private RLButton pickup, use, dash;
        private RLValue moveX, moveY;

        internal int PlayerId => provider == null ? -1 : (int)provider.GetID();

        private void Awake() => All.Add(this);
        private void OnDestroy() => All.Remove(this);

        // Wraps the scheme's inputs. A field that already holds one of our wrappers is unwrapped
        // first, so wrapping the same scheme twice never nests.
        internal void Wrap(PlayerControls.ControlSchemeData s, PlayerIDProvider idProvider)
        {
            provider = idProvider;
            s.m_pickupButton = pickup = new RLButton(Human(s.m_pickupButton), PlayerInputLookup.LogicalButtonID.PickupAndDrop);
            s.m_worksurfaceUseButton = use = new RLButton(Human(s.m_worksurfaceUseButton), PlayerInputLookup.LogicalButtonID.WorkstationInteract);
            s.m_dashButton = dash = new RLButton(Human(s.m_dashButton), PlayerInputLookup.LogicalButtonID.Dash);
            s.m_moveX = moveX = new RLValue(Human(s.m_moveX), PlayerInputLookup.LogicalValueID.MovementX);
            s.m_moveY = moveY = new RLValue(Human(s.m_moveY), PlayerInputLookup.LogicalValueID.MovementY);
        }

        private static ILogicalButton Human(ILogicalButton b) => b is RLButton rl ? rl.Human : b;
        private static ILogicalValue Human(ILogicalValue v) => v is RLValue rl ? rl.Human : v;

        // x, y: stick in [-1, 1]. Tested in game: x = +1 moves right, y = +1 moves DOWN on screen.
        // A tap must stay down for at least one game frame: press events are generated when the game
        // polls IsDown(), so a press released before the next poll is lost.
        internal void Set(float x, float y, bool pickupDown, bool useDown, bool dashDown)
        {
            if (pickup == null) return;
            moveX.SetValue(Mathf.Clamp(x, -1f, 1f));
            moveY.SetValue(Mathf.Clamp(y, -1f, 1f));
            pickup.SetIsDown(pickupDown);
            use.SetIsDown(useDown);
            dash.SetIsDown(dashDown);
        }

        internal void Release() => Set(0f, 0f, false, false, false);
    }

    // NetworkLogicalButton is what the host uses for remote players' buttons: state set from outside,
    // and with requiresAppFocus = false its CanProcessInput() ignores window focus. That matters:
    // LogicalButtonBase discards press events while CanProcessInput() is false, and in game a merged
    // button that kept the focus check (plain ComboLogicalButton) lost every unfocused tap (pickup,
    // dash) while movement still worked. The human input stays gated on its own (GateLogicalButton ->
    // PlayerControls.CanButtonBePressed), so it is still ignored while unfocused.
    internal sealed class RLButton : NetworkLogicalButton
    {
        internal readonly ILogicalButton Human;

        internal RLButton(ILogicalButton human, PlayerInputLookup.LogicalButtonID id) : base(human, id, false)
        {
            Human = human;
        }

        public override bool IsDown() => base.IsDown() || (Human != null && Human.IsDown());
    }

    // Stick axis: whichever of RL / human has the larger magnitude (like ComboLogicalValue.AbsMax).
    internal sealed class RLValue : NetworkLogicalValue
    {
        internal readonly ILogicalValue Human;

        internal RLValue(ILogicalValue human, PlayerInputLookup.LogicalValueID id) : base(human, id)
        {
            Human = human;
        }

        public override float GetValue()
        {
            float rl = base.GetValue(), human = Human == null ? 0f : Human.GetValue();
            return Mathf.Abs(rl) >= Mathf.Abs(human) ? rl : human;
        }
    }
}
