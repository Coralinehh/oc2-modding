using System.Collections.Generic;
using HarmonyLib;
using UnityEngine;

namespace OC2Modding
{
    /*
     * RL input injection prototype (doc/rl_obs_encoding.zh-CN.md section 8).
     *
     * Every local chef's ControlSchemeData gets its J / K / L buttons and stick axes replaced by
     * "merged" inputs at level start: RL state OR keyboard for buttons, RL + keyboard (clamped)
     * for the stick. With no RL input they behave exactly like the keyboard.
     *
     * The merged inputs subclass the game's own NetworkLogicalButton / NetworkLogicalValue (used
     * for remote players online), so press/release edge detection is the game's, and the RL half
     * does not require the window to be focused. The keyboard half still goes through the game's
     * original gate (focus, menus).
     *
     * F11 toggles RL driving. With no Python bridge yet, the prototype drives chef 0 with a
     * built-in looping test script; turning it off clears all RL input.
     *
     * HumanMuted (set by RLRecorder while it records) hides the keyboard half from the game, so
     * the chef only does what was written through SetAction; the recorder reads the keyboard
     * half itself (HumanIsDown / HumanValue) and quantizes it to RL actions.
     */
    public static class RLInput
    {
        private const KeyCode ToggleKey = KeyCode.F11;

        /* Doc 8.2: direction index -> stick (x, y), y = +1 is screen down (= game MovementY) */
        private static readonly Vector2[] Directions =
        {
            new Vector2(0, 0),   // 0 still
            new Vector2(0, -1),  // 1 up
            new Vector2(1, -1),  // 2 up-right
            new Vector2(1, 0),   // 3 right
            new Vector2(1, 1),   // 4 down-right
            new Vector2(0, 1),   // 5 down
            new Vector2(-1, 1),  // 6 down-left
            new Vector2(-1, 0),  // 7 left
            new Vector2(-1, -1), // 8 up-left
        };

        public class ChefInput
        {
            public MergedButton Pickup;   // J
            public MergedButton Use;      // K
            public MergedButton Dash;     // L
            public MergedValue MoveX;
            public MergedValue MoveY;

            public int Direction;
            public bool J, K, L;

            public void Set(int direction, bool j, bool k, bool l)
            {
                Direction = (direction >= 0 && direction < Directions.Length) ? direction : 0;
                J = j; K = k; L = l;
                Pickup.SetIsDown(j);
                Use.SetIsDown(k);
                Dash.SetIsDown(l);
                MoveX.SetValue(Directions[Direction].x);
                MoveY.SetValue(Directions[Direction].y);
            }
        }

        private static readonly Dictionary<PlayerControls, ChefInput> chefs = new Dictionary<PlayerControls, ChefInput>();

        private static bool driving = false;

        /* While true the merged inputs ignore the keyboard half (see the class comment) */
        public static bool HumanMuted = false;
        private static bool savedRunInBackground;
        private static float scriptStart;

        public static void Awake()
        {
            Harmony.CreateAndPatchAll(typeof(RLInput));
        }

        public static void Update()
        {
            if (Input.GetKeyDown(ToggleKey))
            {
                driving = !driving;
                if (driving)
                {
                    // Unity pauses the whole game when the window loses focus unless told otherwise
                    savedRunInBackground = Application.runInBackground;
                    Application.runInBackground = true;
                    scriptStart = Time.time;
                    GameLog.LogMessage($"RL input ON: test script drives chef 0 ({chefs.Count} chefs wired)");
                }
                else
                {
                    ClearAll();
                    Application.runInBackground = savedRunInBackground;
                    GameLog.LogMessage("RL input OFF");
                }
            }

            if (driving && !RLBridge.Active && !RLRecorder.Recording)
            {
                RunTestScript();
            }
        }

        /* ---------- Public API for the future Python bridge ---------- */

        /* Chefs in doc 7.2 order: sorted by player id */
        public static List<KeyValuePair<PlayerControls, ChefInput>> ChefsInOrder()
        {
            Prune();
            var list = new List<KeyValuePair<PlayerControls, ChefInput>>(chefs);
            list.Sort((a, b) => ((int)a.Key.PlayerIDProvider.GetID()).CompareTo((int)b.Key.PlayerIDProvider.GetID()));
            return list;
        }

        /* Set one chef's action (doc 8.1). Returns false if there is no such chef. */
        public static bool SetAction(int chefIndex, int direction, bool j, bool k, bool l)
        {
            var ordered = ChefsInOrder();
            if (chefIndex < 0 || chefIndex >= ordered.Count)
            {
                return false;
            }
            ordered[chefIndex].Value.Set(direction, j, k, l);
            return true;
        }

        public static ChefInput GetInput(PlayerControls controls)
        {
            ChefInput input;
            return controls != null && chefs.TryGetValue(controls, out input) ? input : null;
        }

        public static bool Driving
        {
            get { return driving; }
        }

        public static void ClearAll()
        {
            foreach (var input in chefs.Values)
            {
                input.Set(0, false, false, false);
            }
        }

        /* ---------- Installation ---------- */

        // Called for every local chef when chefs are assigned to users (each level start);
        // the same ControlSchemeData object is shared by the client and server control impls.
        [HarmonyPatch(typeof(PlayerControls), nameof(PlayerControls.SetControlSchemeData))]
        [HarmonyPostfix]
        private static void SetControlSchemeData_Postfix(PlayerControls __instance, PlayerControls.ControlSchemeData _controlScheme)
        {
            if (_controlScheme == null || _controlScheme.m_pickupButton is MergedButton)
            {
                return;
            }

            var input = new ChefInput
            {
                Pickup = new MergedButton(_controlScheme.m_pickupButton, PlayerInputLookup.LogicalButtonID.PickupAndDrop),
                Use = new MergedButton(_controlScheme.m_worksurfaceUseButton, PlayerInputLookup.LogicalButtonID.WorkstationInteract),
                Dash = new MergedButton(_controlScheme.m_dashButton, PlayerInputLookup.LogicalButtonID.Dash),
                MoveX = new MergedValue(_controlScheme.m_moveX, PlayerInputLookup.LogicalValueID.MovementX),
                MoveY = new MergedValue(_controlScheme.m_moveY, PlayerInputLookup.LogicalValueID.MovementY),
            };
            _controlScheme.m_pickupButton = input.Pickup;
            _controlScheme.m_worksurfaceUseButton = input.Use;
            _controlScheme.m_dashButton = input.Dash;
            _controlScheme.m_moveX = input.MoveX;
            _controlScheme.m_moveY = input.MoveY;

            Prune();
            chefs[__instance] = input;
            OC2Modding.Log.LogInfo($"RL input wired to {__instance.gameObject.name} ({__instance.PlayerIDProvider.GetID()})");
        }

        private static void Prune()
        {
            var dead = new List<PlayerControls>();
            foreach (var key in chefs.Keys)
            {
                if (key == null)
                {
                    dead.Add(key);
                }
            }
            foreach (var key in dead)
            {
                chefs.Remove(key);
            }
        }

        /* ---------- Test script (until the Python bridge exists) ---------- */

        private struct Step
        {
            public float Duration;
            public int Direction;
            public bool J, K, L;

            public Step(float duration, int direction, bool j = false, bool k = false, bool l = false)
            {
                Duration = duration; Direction = direction; J = j; K = k; L = l;
            }
        }

        // Walk a square and both diagonals, tap J twice, dash right, then hold K.
        private static readonly Step[] Script =
        {
            new Step(0.5f, 0),
            new Step(1.0f, 1), new Step(1.0f, 3), new Step(1.0f, 5), new Step(1.0f, 7),
            new Step(0.5f, 2), new Step(0.5f, 6),
            new Step(0.3f, 0),
            new Step(0.2f, 0, j: true), new Step(0.5f, 0),
            new Step(0.2f, 0, j: true), new Step(0.5f, 0),
            new Step(0.2f, 3, l: true), new Step(0.6f, 0),
            new Step(1.5f, 0, k: true), new Step(0.5f, 0),
        };

        private static float scriptLength = -1f;

        private static void RunTestScript()
        {
            var ordered = ChefsInOrder();
            if (ordered.Count == 0)
            {
                return;
            }

            if (scriptLength < 0f)
            {
                scriptLength = 0f;
                foreach (var s in Script)
                {
                    scriptLength += s.Duration;
                }
            }

            float t = (Time.time - scriptStart) % scriptLength;
            foreach (var step in Script)
            {
                if (t < step.Duration)
                {
                    ordered[0].Value.Set(step.Direction, step.J, step.K, step.L);
                    return;
                }
                t -= step.Duration;
            }
        }
    }

    /* RL state OR keyboard. Edge detection and focus handling come from NetworkLogicalButton. */
    public class MergedButton : NetworkLogicalButton
    {
        private readonly ILogicalButton human;

        public MergedButton(ILogicalButton humanButton, PlayerInputLookup.LogicalButtonID id)
            : base(humanButton, id, false)
        {
            human = humanButton;
        }

        public override bool IsDown()
        {
            return base.IsDown() || (!RLInput.HumanMuted && HumanIsDown());
        }

        /* The keyboard half alone, whether or not it is muted */
        public bool HumanIsDown()
        {
            return human != null && human.IsDown();
        }
    }

    /* RL value + keyboard value, clamped to [-1, 1] */
    public class MergedValue : NetworkLogicalValue
    {
        private readonly ILogicalValue human;

        public MergedValue(ILogicalValue humanValue, PlayerInputLookup.LogicalValueID id)
            : base(humanValue, id)
        {
            human = humanValue;
        }

        public override float GetValue()
        {
            return Mathf.Clamp(base.GetValue() + (RLInput.HumanMuted ? 0f : HumanValue()), -1f, 1f);
        }

        /* The keyboard half alone, whether or not it is muted */
        public float HumanValue()
        {
            return human != null ? human.GetValue() : 0f;
        }
    }
}
