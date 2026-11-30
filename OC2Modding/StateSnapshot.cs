using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using HarmonyLib;
using Newtonsoft.Json;
using OrderController;
using Team17.Online.Multiplayer.Messaging;
using UnityEngine;

namespace OC2Modding
{
    /*
     * Press F12 to start / stop auto capture: while on, one snapshot of game state is written
     * every 0.5 s (real time) to <persistentDataPath>/OC2Modding/snapshots/auto_<start time>/,
     * skipping menus and loading screens. Feeds the RL observation encoder (rl/) and its
     * tests; see doc/rl_obs_encoding.zh-CN.md.
     *
     * Reads server-side objects, so it only works on the host (always true in local play).
     * Private field names were verified against lib/Assembly-CSharp.dll.
     */
    public static class StateSnapshot
    {
        private const KeyCode SnapshotKey = KeyCode.F12;

        /* Orders */
        private static readonly FieldInfo f_activeOrders     = AccessTools.Field(typeof(ServerOrderControllerBase), "m_activeOrders");
        private static readonly FieldInfo f_maxOrders        = AccessTools.Field(typeof(ServerOrderControllerBase), "m_maxOrdersAllowed");
        private static readonly FieldInfo f_timerUntilOrder  = AccessTools.Field(typeof(ServerOrderControllerBase), "m_timerUntilOrder");
        private static readonly FieldInfo f_comboIndex       = AccessTools.Field(typeof(ServerOrderControllerBase), "m_comboIndex");

        /* Round timer */
        private static readonly FieldInfo f_timeLimit        = AccessTools.Field(typeof(ServerRoundTimer), "m_timeLimit");

        /* Cooking */
        private static readonly FieldInfo f_cookingData      = AccessTools.Field(typeof(ServerCookingHandler), "m_ServerData");

        /* Washing */
        private static readonly FieldInfo f_washingStation   = AccessTools.Field(typeof(ServerWashingStation), "m_washingStation");
        private static readonly FieldInfo f_cleaningTimer    = AccessTools.Field(typeof(ServerWashingStation), "m_cleaningTimer");
        private static readonly FieldInfo f_washPlateCount   = AccessTools.Field(typeof(ServerWashingStation), "m_plateCount");
        private static readonly FieldInfo f_washInteractor   = AccessTools.Field(typeof(ServerWashingStation), "m_interactor");

        /* Who is chopping */
        private static readonly FieldInfo f_wsInteracters    = AccessTools.Field(typeof(ServerWorkstation), "m_interacters");
        private static readonly FieldInfo f_interacterObject = AccessTools.Field(AccessTools.Inner(typeof(ServerWorkstation), "Interacter"), "m_object");

        /* Grid / stations */
        private static readonly FieldInfo f_gridOccupancy    = AccessTools.Field(typeof(GridManager), "m_gridOccupancy");
        private static readonly FieldInfo f_gridCellSize     = AccessTools.Field(typeof(QuadGridManager), "m_size");
        private static readonly FieldInfo f_fireStrength     = AccessTools.Field(typeof(ServerFlammable), "m_fireStrength");
        /* Items */
        private static readonly FieldInfo f_ingredientNode   = AccessTools.Field(typeof(IngredientPropertiesComponent), "m_ingredientOrderNode");
        private static readonly FieldInfo f_stackItems       = AccessTools.Field(typeof(ServerStack), "m_stackItems");

        /* Chefs */
        private static readonly FieldInfo f_controlsPlayer   = AccessTools.Field(typeof(ClientPlayerControlsImpl_Default), "m_controlsPlayer");
        private static readonly FieldInfo f_controls         = AccessTools.Field(typeof(ClientPlayerControlsImpl_Default), "m_controls");
        private static readonly FieldInfo f_aimingThrow      = AccessTools.Field(typeof(ClientPlayerControlsImpl_Default), "m_aimingThrow");
        private static readonly FieldInfo f_iCarrier        = AccessTools.Field(typeof(ClientPlayerControlsImpl_Default), "m_iCarrier");

        /* F12 toggles auto capture: one snapshot every AutoInterval seconds (real time) */
        private const float AutoInterval = 0.5f;
        private static bool autoCapture = false;
        private static float nextCaptureTime = 0f;
        private static string sessionDir = null;
        private static int sessionCount = 0;

        private static string SnapshotRoot
        {
            get { return Application.persistentDataPath + "/OC2Modding/snapshots"; }
        }

        public static void Update()
        {
            if (Input.GetKeyDown(SnapshotKey))
            {
                autoCapture = !autoCapture;
                if (autoCapture)
                {
                    sessionDir = SnapshotRoot + "/auto_" + DateTime.Now.ToString("yyyyMMdd_HHmmss");
                    sessionCount = 0;
                    nextCaptureTime = Time.unscaledTime;
                    GameLog.LogMessage($"Auto snapshot ON (every {AutoInterval}s)");
                    OC2Modding.Log.LogInfo($"Auto snapshots go to '{sessionDir}'");
                }
                else
                {
                    GameLog.LogMessage($"Auto snapshot OFF: {sessionCount} saved");
                }
            }

            if (autoCapture && Time.unscaledTime >= nextCaptureTime)
            {
                // Keep a steady cadence; if a frame hitch made us fall behind, resync instead of bursting
                nextCaptureTime += AutoInterval;
                if (nextCaptureTime < Time.unscaledTime)
                {
                    nextCaptureTime = Time.unscaledTime + AutoInterval;
                }

                if (Capture(sessionDir))
                {
                    sessionCount++;
                }
            }
        }

        /*
         * Writes one snapshot into dir. Returns false (and writes nothing) when not in a level,
         * so menus and loading screens are skipped.
         */
        public static bool Capture(string dir)
        {
            Dictionary<string, object> snap = Build();
            if (snap == null)
            {
                return false;
            }
            var errors = (List<string>)snap["errors"];

            try
            {
                Directory.CreateDirectory(dir);
                string fileName = "snapshot_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + ".json";
                File.WriteAllText(Path.Combine(dir, fileName), JsonConvert.SerializeObject(snap, Formatting.None));

                if (errors.Count > 0)
                {
                    OC2Modding.Log.LogWarning($"State snapshot {fileName} has {errors.Count} errors: {string.Join("; ", errors.ToArray())}");
                }
                return true;
            }
            catch (Exception e)
            {
                OC2Modding.Log.LogError($"Failed to write state snapshot:\n{e}");
                GameLog.LogMessage("Snapshot failed, see BepInEx log");
                autoCapture = false; // don't keep failing every 0.5 s
                return false;
            }
        }

        /*
         * Builds one snapshot (the JSON object the encoder reads). Returns null when not in a
         * level (menu, loading screen), or not the host. Section failures go to "errors".
         */
        public static Dictionary<string, object> Build()
        {
            ServerKitchenFlowControllerBase flow = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            if (flow == null)
            {
                return null;
            }
            ServerTeamMonitor monitor = flow.GetMonitorForTeam(TeamID.One);

            var snap = new Dictionary<string, object>();
            var errors = new List<string>();

            snap["capturedAt"] = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff");
            snap["unityTime"] = R(Time.time);
            snap["frame"] = Time.frameCount;
            snap["isHost"] = OC2Helpers.IsHostPlayer();

            Section(snap, errors, "level",        () => ReadLevel());
            Section(snap, errors, "flow",         () => ReadFlow(flow));
            Section(snap, errors, "score",        () => ReadScore(monitor));
            Section(snap, errors, "orders",       () => ReadOrders(monitor));
            Section(snap, errors, "chefs",        () => ReadChefs());
            Section(snap, errors, "grids",        () => ReadGrids());
            Section(snap, errors, "stations",     () => ReadStations());
            Section(snap, errors, "washing",      () => ReadWashing());
            Section(snap, errors, "items",        () => ReadItems());

            snap["errors"] = errors;
            return snap;
        }

        /* ---------- Sections ---------- */

        private static object ReadLevel()
        {
            GameSession session = GameUtils.GetGameSession();
            if (session == null)
            {
                return null;
            }

            var variant = session.LevelSettings.SceneDirectoryVarientEntry;
            int levelId = GameUtils.GetLevelID();
            OC2Helpers.DlcAndLevel dal = OC2Helpers.getLevelName(session.DLC, levelId);

            return new Dictionary<string, object>
            {
                { "levelConfig", NameOf(variant.LevelConfig) },
                { "name", (dal.dlc + " " + dal.level).Trim() },
                { "dlc", session.DLC },
                { "levelId", levelId },
                { "gameMode", session.GameModeKind.ToString() },
                { "playerCount", OC2Helpers.GetCurrentPlayerCount() },
                { "starScores", new int[] { variant.OneStarScore, variant.TwoStarScore, variant.ThreeStarScore, variant.FourStarScore } },
            };
        }

        private static object ReadFlow(ServerKitchenFlowControllerBase flow)
        {
            if (flow == null)
            {
                return null;
            }

            var result = new Dictionary<string, object>
            {
                { "controller", flow.GetType().Name },
                { "inRound", flow.InRound },
                { "paused", T17InGameFlow.Instance != null && T17InGameFlow.Instance.IsPauseMenuOpen() },
            };

            IServerRoundTimer timer = flow.RoundTimer;
            if (timer != null)
            {
                result["roundTimerType"] = timer.GetType().Name;
                result["timerValue"] = R(timer.TimeElapsed);

                // Only ServerRoundTimer (and subclasses) have a limit; the unlimited timer does not.
                // Despite its name, TimeElapsed counts DOWN on ServerRoundTimer: snapshots showed it
                // falling 137.6 -> 90.4 -> 70.7 in step with Time.time, matching order countdowns.
                if (timer is ServerRoundTimer)
                {
                    float limit = Get<float>(f_timeLimit, timer);
                    result["timeLimit"] = R(limit);
                    result["timeRemaining"] = R(timer.TimeElapsed);
                    result["timeElapsed"] = R(limit - timer.TimeElapsed);
                }
            }

            return result;
        }

        private static object ReadScore(ServerTeamMonitor monitor)
        {
            if (monitor == null || monitor.Score == null)
            {
                return null;
            }

            var score = monitor.Score;
            return new Dictionary<string, object>
            {
                { "total", score.GetTotalScore() },
                { "base", score.TotalBaseScore },
                { "tips", score.TotalTipsScore },
                { "multiplier", score.TotalMultiplier },
                { "combo", score.TotalCombo },
                { "comboMaintained", score.ComboMaintained },
                { "expireDeductions", score.TotalTimeExpireDeductions },
                { "deliveries", score.TotalSuccessfulDeliveries },
            };
        }

        private static object ReadOrders(ServerTeamMonitor monitor)
        {
            if (monitor == null || monitor.OrdersController == null)
            {
                return null;
            }

            ServerOrderControllerBase controller = monitor.OrdersController;
            var active = Get<List<ServerOrderData>>(f_activeOrders, controller);

            /*
             * Combo target, mirroring ServerTeamMonitor.OnFoodDelivered + ServerOrderControllerBase.IsComboOrder:
             *  - TotalCombo > 0: the delivery continues the combo iff it is m_activeOrders[m_comboIndex]
             *  - TotalCombo == 0: "restart" mode, only the order at index 0 starts a combo; m_comboIndex
             *    is overwritten with whatever index gets delivered, so its value is meaningless here
             * Since a combo can only start at index 0 and m_comboIndex is untouched while it lasts,
             * the target should always be index 0; computing it this way lets snapshots confirm that.
             */
            int comboIndex = Get<int>(f_comboIndex, controller);
            int totalCombo = monitor.Score == null ? 0 : monitor.Score.TotalCombo;
            int comboTargetIndex = totalCombo > 0 ? comboIndex : 0;
            if (active == null || comboTargetIndex < 0 || comboTargetIndex >= active.Count)
            {
                comboTargetIndex = -1;
            }

            var list = new List<object>();
            if (active != null)
            {
                for (int i = 0; i < active.Count; i++)
                {
                    ServerOrderData order = active[i];
                    var entry = order.RecipeListEntry;
                    OrderDefinitionNode recipe = entry == null ? null : entry.m_order;
                    AssembledDefinitionNode root = recipe == null ? null : recipe.Convert();

                    list.Add(new Dictionary<string, object>
                    {
                        { "index", i },
                        { "id", order.ID.m_id },
                        { "recipe", NameOf(recipe) },
                        { "recipeUid", recipe == null ? -1 : recipe.m_uID },
                        { "contents", DescribeContents(root, optional: false) },
                        { "optional", DescribeContents(root, optional: true) },
                        { "baseScore", entry == null ? 0 : entry.m_scoreForMeal },
                        { "remaining", R(order.Remaining) },
                        { "lifetime", R(order.Lifetime) },
                        { "remainingRatio", order.Lifetime > 0f ? R(order.Remaining / order.Lifetime) : 0f },
                        { "comboTarget", i == comboTargetIndex },
                    });
                }
            }

            return new Dictionary<string, object>
            {
                { "maxOrders", Get<int>(f_maxOrders, controller) },
                { "timerUntilOrder", R(Get<float>(f_timerUntilOrder, controller)) },
                { "comboIndex", comboIndex },
                { "comboTargetIndex", comboTargetIndex },
                { "active", list },
            };
        }

        private static object ReadChefs()
        {
            var chefs = new List<KeyValuePair<int, object>>();
            Dictionary<GameObject, string> operating = FindOperatingChefs();

            foreach (var impl in UnityEngine.Object.FindObjectsOfType<ClientPlayerControlsImpl_Default>())
            {
                var idProvider = Get<PlayerIDProvider>(f_controlsPlayer, impl);
                var controls = Get<PlayerControls>(f_controls, impl);
                int playerId = idProvider == null ? -1 : (int)idProvider.GetID();

                Vector3 chefPos = impl.transform.position;
                string operatingOn = OperatingOn(operating, impl.gameObject);

                var chef = new Dictionary<string, object>
                {
                    { "player", playerId },
                    { "object", impl.gameObject.name },
                    { "pos", Vec(chefPos) },
                    { "aimingThrow", Get<bool>(f_aimingThrow, impl) },
                    // Chopping / washing: the chef is registered as the station's current worker
                    { "operating", operatingOn != null },
                    { "operatingOn", operatingOn },
                };

                if (controls != null)
                {
                    chef["facing"] = XZ(controls.transform.forward.normalized);
                    if (controls.Motion != null)
                    {
                        chef["velocity"] = Vec(controls.Motion.GetVelocity());
                    }
                    ReadInteractionTargets(chef, impl, controls, chefPos);

                    // The action RL was injecting at capture time (RLInput), for checking its effect
                    var rl = RLInput.GetInput(controls);
                    if (rl != null)
                    {
                        chef["rlInput"] = new Dictionary<string, object>
                        {
                            { "driving", RLInput.Driving },
                            { "direction", rl.Direction },
                            { "j", rl.J },
                            { "k", rl.K },
                            { "l", rl.L },
                        };
                    }
                }

                chefs.Add(new KeyValuePair<int, object>(playerId, chef));
            }

            chefs.Sort((a, b) => a.Key.CompareTo(b.Key));
            return chefs.ConvertAll(kv => kv.Value);
        }

        /*
         * Chefs currently chopping or washing, keyed by the chef GameObject the station records.
         * (Not PlayerControls' session interaction: that is only used by cannons, terminals and
         * pushable objects.)
         */
        private static Dictionary<GameObject, string> FindOperatingChefs()
        {
            var result = new Dictionary<GameObject, string>();

            foreach (var station in UnityEngine.Object.FindObjectsOfType<ServerWorkstation>())
            {
                // List<ServerWorkstation.Interacter>, a private nested type, so read it untyped
                var interacters = Get<System.Collections.IEnumerable>(f_wsInteracters, station);
                if (interacters == null)
                {
                    continue;
                }

                foreach (object interacter in interacters)
                {
                    var worker = Get<GameObject>(f_interacterObject, interacter);
                    if (worker != null)
                    {
                        result[worker] = "chop:" + station.gameObject.name;
                    }
                }
            }

            foreach (var sink in UnityEngine.Object.FindObjectsOfType<ServerWashingStation>())
            {
                var interactor = Get<GameObject>(f_washInteractor, sink);
                if (interactor != null)
                {
                    result[interactor] = "wash:" + sink.gameObject.name;
                }
            }

            return result;
        }

        private static string OperatingOn(Dictionary<GameObject, string> operating, GameObject chef)
        {
            foreach (var pair in operating)
            {
                // The station may record the chef root or one of its children
                if (pair.Key == chef || pair.Key.transform.IsChildOf(chef.transform))
                {
                    return pair.Value;
                }
            }
            return null;
        }

        /*
         * J / K targets, mirroring the game's own button handling:
         *   J (ClientPlayerControlsImpl_Default.Update_Carry + PlayerControlsHelper.PlaceHeldItem_Client)
         *     holding something -> m_iHandlePlacement, or drop on the floor if there is none
         *     empty hands       -> m_iHandlePickup if it accepts this carrier
         *     otherwise         -> m_interactable if it uses the pickup button
         *   K (Update_Interact)   -> m_interactable (the held item itself for an extinguisher);
         *                            with no interactable, a held throwable means aim / throw
         * The candidates come from PlayerControls.FindNearbyObjects, refreshed every frame for
         * locally controlled chefs.
         */
        private static void ReadInteractionTargets(Dictionary<string, object> chef, ClientPlayerControlsImpl_Default impl, PlayerControls controls, Vector3 chefPos)
        {
            PlayerControls.InteractionObjects io = controls.CurrentInteractionObjects;
            if (io == null)
            {
                return;
            }

            var carrier = Get<ICarrier>(f_iCarrier, impl);
            GameObject carried = carrier == null ? null : carrier.InspectCarriedItem();

            object jTarget = null;
            string jAction;
            if (carried != null)
            {
                jTarget = io.m_iHandlePlacement;
                jAction = jTarget != null ? "place" : "drop";
            }
            else if (io.m_iHandlePickup != null && carrier != null && io.m_iHandlePickup.CanHandlePickup(carrier))
            {
                jTarget = io.m_iHandlePickup;
                jAction = "pickup";
            }
            else if (io.m_interactable != null && io.m_interactable.UsePlacementButton)
            {
                jTarget = io.m_interactable;
                jAction = "interact";
            }
            else
            {
                jAction = null;
            }

            object kTarget = io.m_interactable;
            string kAction;
            if (kTarget != null)
            {
                kAction = "interact";
            }
            else if (carried != null && carried.GetComponent<ServerThrowableItem>() != null)
            {
                kAction = "throw";
            }
            else
            {
                kAction = null;
            }

            chef["jAction"] = jAction;
            chef["jTarget"] = DescribeTarget(jTarget, chefPos);
            chef["kAction"] = kAction;
            chef["kTarget"] = DescribeTarget(kTarget, chefPos);

            // Raw candidates, for checking the mirrored logic against what the game highlights
            chef["nearby"] = new Dictionary<string, object>
            {
                { "scanned", NameOf(io.m_TheOriginalHandlePickup) },
                { "pickupHandler", HandlerName(io.m_iHandlePickup) },
                { "placementHandler", HandlerName(io.m_iHandlePlacement) },
                { "interactable", HandlerName(io.m_interactable) },
            };
        }

        private static Dictionary<string, object> DescribeTarget(object handler, Vector3 chefPos)
        {
            var behaviour = handler as MonoBehaviour;
            if (behaviour == null)
            {
                return null;
            }

            GameObject go = behaviour.gameObject;
            Vector3 p = go.transform.position;
            return new Dictionary<string, object>
            {
                { "object", go.name },
                { "handler", handler.GetType().Name },
                { "entityId", EntityId(go) },
                { "pos", Vec(p) },
                { "rel", new float[] { R(p.x - chefPos.x), R(p.z - chefPos.z) } }, // world units, x/z
                { "isItem", go.GetComponent<ServerCarryableItem>() != null },
                { "isStation", go.GetComponent<ServerAttachStation>() != null },
            };
        }

        private static string HandlerName(object handler)
        {
            var behaviour = handler as MonoBehaviour;
            return behaviour == null ? null : behaviour.gameObject.name + " (" + handler.GetType().Name + ")";
        }

        private static object ReadWashing()
        {
            var list = new List<object>();

            foreach (var sink in UnityEngine.Object.FindObjectsOfType<ServerWashingStation>())
            {
                var station = Get<WashingStation>(f_washingStation, sink);
                list.Add(new Dictionary<string, object>
                {
                    { "object", sink.gameObject.name },
                    { "entityId", EntityId(sink.gameObject) },
                    { "pos", Pos(sink) },
                    { "plateCount", Get<int>(f_washPlateCount, sink) },
                    { "cleaningTimer", R(Get<float>(f_cleaningTimer, sink)) },
                    { "cleanPlateTime", station == null ? 0f : R(station.m_cleanPlateTime) },
                });
            }

            return list;
        }

        /*
         * Kitchen grids. Cell (0,0,0) sits at the grid origin and valid indices run from
         * -halfSize to +halfSize (GridManager.GetGridLocationFromPos), so the grid is symmetric
         * around cell 0: grid 0's cell (0,0,0) is the candidate for the observation's origin.
         */
        private static object ReadGrids()
        {
            var list = new List<object>();

            for (int i = 0; i < GridManager.GetActiveCount(); i++)
            {
                GridManager grid = GridManager.GetActive(i);
                if (grid == null)
                {
                    continue;
                }

                var g = new Dictionary<string, object>
                {
                    { "index", i },
                    { "object", grid.gameObject.name },
                    { "type", grid.GetType().Name },
                    { "cell0Pos", Vec(grid.GetPosFromGridLocation(new GridIndex(0, 0, 0))) },
                    { "rotationY", R(grid.transform.eulerAngles.y) },
                };

                Point3 half = grid.GetGridHalfSize();
                g["halfSize"] = new int[] { half.X, half.Y, half.Z };

                if (grid is QuadGridManager)
                {
                    g["cellSize"] = Vec(Get<Vector3>(f_gridCellSize, grid));
                }

                // Bounds of the cells actually occupied by stations
                var occupancy = Get<Dictionary<GridIndex, GameObject>>(f_gridOccupancy, grid);
                if (occupancy != null && occupancy.Count > 0)
                {
                    int minX = int.MaxValue, maxX = int.MinValue, minZ = int.MaxValue, maxZ = int.MinValue;
                    foreach (GridIndex cell in occupancy.Keys)
                    {
                        minX = Math.Min(minX, cell.X); maxX = Math.Max(maxX, cell.X);
                        minZ = Math.Min(minZ, cell.Z); maxZ = Math.Max(maxZ, cell.Z);
                    }
                    g["occupiedCells"] = occupancy.Count;
                    g["occupiedMin"] = new int[] { minX, minZ };
                    g["occupiedMax"] = new int[] { maxX, maxZ };
                }

                list.Add(g);
            }

            return list;
        }

        /*
         * Stations = whatever occupies grid cells (StaticGridLocation registers each station into
         * GridManager.m_gridOccupancy). A station spanning several cells appears under each of
         * them, which gives its footprint.
         */
        private static object ReadStations()
        {
            var list = new List<object>();
            var registered = new HashSet<GameObject>();

            // A plate-return station is a drying rack iff some sink points at it
            // (ServerWashingStation.StartSynchronising wires itself up the same way)
            var dryingRacks = new HashSet<GameObject>();
            foreach (var sink in UnityEngine.Object.FindObjectsOfType<ServerWashingStation>())
            {
                var def = Get<WashingStation>(f_washingStation, sink);
                if (def != null && def.m_dryingStation != null)
                {
                    dryingRacks.Add(def.m_dryingStation.gameObject);
                }
            }

            for (int g = 0; g < GridManager.GetActiveCount(); g++)
            {
                GridManager grid = GridManager.GetActive(g);
                var occupancy = grid == null ? null : Get<Dictionary<GridIndex, GameObject>>(f_gridOccupancy, grid);
                if (occupancy == null)
                {
                    continue;
                }

                // Group cells by occupant
                var cellsByStation = new Dictionary<GameObject, List<GridIndex>>();
                foreach (var pair in occupancy)
                {
                    if (pair.Value == null)
                    {
                        continue;
                    }

                    List<GridIndex> cells;
                    if (!cellsByStation.TryGetValue(pair.Value, out cells))
                    {
                        cells = new List<GridIndex>();
                        cellsByStation[pair.Value] = cells;
                    }
                    cells.Add(pair.Key);
                }

                foreach (var pair in cellsByStation)
                {
                    registered.Add(pair.Key);
                    list.Add(DescribeStation(pair.Key, g, grid, pair.Value, dryingRacks));
                }
            }

            // Attach stations that never registered on a grid (seen: the serving window,
            // workstation_plate_station). Derive their cells from collider bounds instead.
            var unregistered = new List<string>();
            foreach (var station in UnityEngine.Object.FindObjectsOfType<ServerAttachStation>())
            {
                GameObject go = station.gameObject;
                if (registered.Contains(go))
                {
                    continue;
                }
                unregistered.Add(go.name);

                GridManager grid = GameUtils.GetGridManager(station.transform);
                Bounds bounds;
                List<GridIndex> cells = CellsFromBounds(go, grid, out bounds);

                Dictionary<string, object> desc;
                if (cells.Count > 0)
                {
                    desc = DescribeStation(go, GridNumber(grid), grid, cells, dryingRacks);
                }
                else
                {
                    desc = new Dictionary<string, object>
                    {
                        { "object", go.name },
                        { "kind", StationKind(go, dryingRacks) },
                        { "entityId", EntityId(go) },
                        { "center", Pos(go.transform) },
                    };
                }
                desc["registered"] = false;
                desc["boundsMin"] = Vec(bounds.min);
                desc["boundsMax"] = Vec(bounds.max);
                list.Add(desc);
            }

            return new Dictionary<string, object>
            {
                { "count", list.Count },
                { "unregisteredAttachStations", unregistered },
                { "list", list },
            };
        }

        /* Grid cells covered by the object's solid colliders (triggers only if there are no solid ones) */
        private static List<GridIndex> CellsFromBounds(GameObject go, GridManager grid, out Bounds bounds)
        {
            bounds = new Bounds(go.transform.position, Vector3.zero);
            var cells = new List<GridIndex>();

            Collider[] colliders = go.GetComponentsInChildren<Collider>();
            bool anySolid = false;
            foreach (var c in colliders)
            {
                anySolid |= !c.isTrigger;
            }

            bool first = true;
            foreach (var c in colliders)
            {
                if (anySolid && c.isTrigger)
                {
                    continue;
                }
                if (first)
                {
                    bounds = c.bounds;
                    first = false;
                }
                else
                {
                    bounds.Encapsulate(c.bounds);
                }
            }

            if (first || grid == null)
            {
                return cells;
            }

            // A cell belongs to the station only if its centre lies strictly inside the bounds.
            // (The serving window's collider pokes ~half a cell out through the back wall, so
            // "any overlap" would wrongly make it 2x2 instead of 2x1.)
            const float eps = 0.05f;
            GridIndex lo = grid.GetUnclampedGridLocationFromPos(bounds.min);
            GridIndex hi = grid.GetUnclampedGridLocationFromPos(bounds.max);
            for (int z = Math.Min(lo.Z, hi.Z); z <= Math.Max(lo.Z, hi.Z); z++)
            {
                for (int x = Math.Min(lo.X, hi.X); x <= Math.Max(lo.X, hi.X); x++)
                {
                    var cell = new GridIndex(x, lo.Y, z);
                    Vector3 c = grid.GetPosFromGridLocation(cell);
                    if (c.x > bounds.min.x + eps && c.x < bounds.max.x - eps &&
                        c.z > bounds.min.z + eps && c.z < bounds.max.z - eps)
                    {
                        cells.Add(cell);
                    }
                }
            }
            return cells;
        }

        private static int GridNumber(GridManager grid)
        {
            for (int i = 0; i < GridManager.GetActiveCount(); i++)
            {
                if (GridManager.GetActive(i) == grid)
                {
                    return i;
                }
            }
            return -1;
        }

        /* Station type following doc/rl_obs_encoding.zh-CN.md section 3.1 (components, not names) */
        private static string StationKind(GameObject go, HashSet<GameObject> dryingRacks)
        {
            if (go.GetComponent<ServerPlateStation>() != null) return "ServingWindow";
            if (go.GetComponent<ServerWashingStation>() != null) return "Sink";
            if (go.GetComponent<ServerPlateReturnStation>() != null) return dryingRacks.Contains(go) ? "DryingRack" : "PlateReturn";
            if (go.GetComponent<ServerRubbishBin>() != null) return "Bin";
            if (go.GetComponent<ServerWorkstation>() != null) return "ChoppingBoard";
            if (go.GetComponent<ServerPickupItemSpawner>() != null) return "Crate";

            var cooker = go.GetComponent<ServerCookingStation>();
            if (cooker != null)
            {
                switch (cooker.StationType)
                {
                    case CookingStationType.Hob: return "Hob";
                    case CookingStationType.DeepFatFryer: return "Fryer";
                    default: return "Cooker:" + cooker.StationType;
                }
            }

            if (go.GetComponent<ServerAttachStation>() != null) return "Counter";
            if (go.GetComponent<ServerFlammable>() != null) return "CornerCounter";
            return "Unknown";
        }

        private static Dictionary<string, object> DescribeStation(GameObject go, int gridIndex, GridManager grid, List<GridIndex> cells, HashSet<GameObject> dryingRacks)
        {
            int minX = int.MaxValue, maxX = int.MinValue, minZ = int.MaxValue, maxZ = int.MinValue;
            Vector3 center = Vector3.zero;
            foreach (GridIndex cell in cells)
            {
                minX = Math.Min(minX, cell.X); maxX = Math.Max(maxX, cell.X);
                minZ = Math.Min(minZ, cell.Z); maxZ = Math.Max(maxZ, cell.Z);
                center += grid.GetPosFromGridLocation(cell);
            }
            center /= cells.Count;

            var d = new Dictionary<string, object>
            {
                { "object", go.name },
                { "kind", StationKind(go, dryingRacks) },
                { "entityId", EntityId(go) },
                { "grid", gridIndex },
                { "center", Vec(center) },              // mean of occupied cell centres
                { "cellMin", new int[] { minX, minZ } },
                { "cellMax", new int[] { maxX, maxZ } },
                { "width", maxX - minX + 1 },           // cells along the grid's x
                { "length", maxZ - minZ + 1 },          // cells along the grid's z
            };

            var components = new List<string>();
            foreach (var sync in go.GetComponents<ServerSynchroniserBase>())
            {
                components.Add(sync.GetType().Name);
            }
            d["components"] = components;

            var flammable = go.GetComponent<ServerFlammable>();
            if (flammable != null)
            {
                d["onFire"] = flammable.OnFire();
                d["fireStrength"] = R(Get<float>(f_fireStrength, flammable));
            }

            var attach = go.GetComponent<ServerAttachStation>();
            if (attach != null)
            {
                GameObject item = attach.InspectItem();
                d["item"] = item == null ? null : new Dictionary<string, object>
                {
                    { "object", item.name },
                    { "entityId", EntityId(item) },
                };
            }

            var crate = go.GetComponent<ServerPickupItemSpawner>();
            if (crate != null)
            {
                d["dispenses"] = NameOf(crate.GetItemPrefab());
            }

            return d;
        }

        /*
         * Every item that exists as a GameObject: anything carryable, plus whatever chefs hold or
         * stations hold (in case some of those, e.g. plate stacks, are not ServerCarryableItem).
         * Container contents (rice in a pot, food on a plate) are order nodes, not GameObjects,
         * so they appear under their container's "contents".
         */
        private static object ReadItems()
        {
            // item -> player id of the chef holding it
            var heldBy = new Dictionary<GameObject, int>();
            foreach (var carrier in UnityEngine.Object.FindObjectsOfType<ServerPlayerAttachmentCarrier>())
            {
                GameObject carried = carrier.InspectCarriedItem();
                if (carried == null)
                {
                    continue;
                }

                PlayerIDProvider id = carrier.GetComponent<PlayerIDProvider>();
                if (id == null)
                {
                    id = carrier.GetComponentInParent<PlayerIDProvider>();
                }
                heldBy[carried] = id == null ? -1 : (int)id.GetID();
            }

            // item -> station it is placed on
            var placedOn = new Dictionary<GameObject, ServerAttachStation>();
            foreach (var station in UnityEngine.Object.FindObjectsOfType<ServerAttachStation>())
            {
                GameObject item = station.InspectItem();
                if (item != null)
                {
                    placedOn[item] = station;
                }
            }

            var objects = new List<GameObject>();
            var seen = new HashSet<GameObject>();
            Action<GameObject> add = go =>
            {
                if (go != null && seen.Add(go))
                {
                    objects.Add(go);
                }
            };

            foreach (var carryable in UnityEngine.Object.FindObjectsOfType<ServerCarryableItem>())
            {
                add(carryable.gameObject);
            }
            foreach (var go in heldBy.Keys)
            {
                add(go);
            }
            foreach (var go in placedOn.Keys)
            {
                add(go);
            }

            var list = new List<object>();
            foreach (var go in objects)
            {
                list.Add(DescribeItem(go, heldBy, placedOn));
            }
            return list;
        }

        private static Dictionary<string, object> DescribeItem(GameObject go, Dictionary<GameObject, int> heldBy, Dictionary<GameObject, ServerAttachStation> placedOn)
        {
            var d = new Dictionary<string, object>
            {
                { "object", go.name },
                { "entityId", EntityId(go) },
                { "pos", Pos(go.transform) },
            };

            // The rigidbody lives on a separate container object (PhysicalAttachment.m_container),
            // not on the item itself, so go through ServerPhysicalAttachment.
            var physical = go.GetComponent<ServerPhysicalAttachment>();
            if (physical != null)
            {
                d["attached"] = physical.IsAttached();
                Rigidbody body = physical.AccessRigidbody();
                if (body != null)
                {
                    d["velocity"] = Vec(body.velocity);
                    d["kinematic"] = body.isKinematic;
                }
            }

            /* Ownership */
            int player;
            if (heldBy.TryGetValue(go, out player))
            {
                d["heldBy"] = player;
            }

            ServerAttachStation station;
            if (placedOn.TryGetValue(go, out station))
            {
                d["onStation"] = new Dictionary<string, object>
                {
                    { "object", station.gameObject.name },
                    { "entityId", station.GetEntityId() },
                    { "pos", Pos(station) },
                };
            }

            /* What the item is made of (for investigation) */
            var components = new List<string>();
            foreach (var sync in go.GetComponents<ServerSynchroniserBase>())
            {
                components.Add(sync.GetType().Name);
            }
            d["components"] = components;

            /* Single ingredient */
            var ingredient = go.GetComponent<IngredientPropertiesComponent>();
            if (ingredient != null)
            {
                d["ingredient"] = NameOf(Get<IngredientOrderNode>(f_ingredientNode, ingredient));
                d["composition"] = DescribeNode(ingredient.GetOrderComposition());
            }

            /* Container: plate, pot, fryer basket ... */
            var container = go.GetComponent<ServerIngredientContainer>();
            if (container != null)
            {
                var contents = new List<string>();
                AssembledDefinitionNode[] nodes = container.GetContents();
                if (nodes != null)
                {
                    foreach (var node in nodes)
                    {
                        contents.Add(DescribeNode(node));
                    }
                }
                d["contents"] = contents;

                var containerDef = go.GetComponent<IngredientContainer>();
                if (containerDef != null)
                {
                    d["capacity"] = containerDef.GetCapacity();
                }
            }

            var plate = go.GetComponent<ServerPlate>();
            if (plate != null)
            {
                d["isPlate"] = true;
                d["reserved"] = plate.IsReserved();
            }

            var stack = go.GetComponent<ServerPlateStackBase>();
            if (stack != null)
            {
                d["plateStack"] = stack.GetType().Name;
                d["stackSize"] = stack.GetSize();
            }

            // The plates in a stack are real objects attached to it (bottom -> top). Food put on
            // a stack goes onto its top plate, so the encoder needs to know which items they are.
            var serverStack = go.GetComponent<ServerStack>();
            if (serverStack != null)
            {
                var members = Get<List<GameObject>>(f_stackItems, serverStack);
                var ids = new List<long>();
                if (members != null)
                {
                    foreach (var member in members)
                    {
                        if (member != null)
                        {
                            ids.Add(EntityId(member));
                        }
                    }
                }
                d["stackItems"] = ids;
            }

            /* Processing state carried by the item itself */
            var cooking = go.GetComponent<ServerCookingHandler>();
            if (cooking != null)
            {
                var data = Get<CookingStateMessage>(f_cookingData, cooking);
                d["cooking"] = new Dictionary<string, object>
                {
                    { "state", data == null ? null : data.m_cookingState.ToString() },
                    { "progress", R(cooking.GetCookingProgress()) },
                    { "cookingTime", R(cooking.AccessCookingTime) },
                    // Pot and fryer basket carry identical components; this tells them apart
                    // ("Pot" / "DeepFatFryer", same name as the cooked wrapper on a plate)
                    { "cookingType", NameOf(cooking.AccessCookingType) },
                };
            }

            var workable = go.GetComponent<ServerWorkableItem>();
            if (workable != null)
            {
                d["chopProgress"] = R(workable.GetProgress());

                // Raw choppable ingredients carry no ingredient node; the prefab they turn into
                // when chopped does, and its node name is what identifies the ingredient.
                var workableDef = go.GetComponent<WorkableItem>();
                GameObject next = workableDef == null ? null : workableDef.GetNextPrefab();
                if (next != null)
                {
                    var nextIngredient = next.GetComponent<IngredientPropertiesComponent>();
                    d["nextPrefab"] = new Dictionary<string, object>
                    {
                        { "object", next.name },
                        { "ingredient", nextIngredient == null ? null : NameOf(Get<IngredientOrderNode>(f_ingredientNode, nextIngredient)) },
                    };
                }
            }

            return d;
        }

        /* ---------- Helpers ---------- */

        private static void Section(Dictionary<string, object> snap, List<string> errors, string name, Func<object> read)
        {
            try
            {
                snap[name] = read();
            }
            catch (Exception e)
            {
                snap[name] = null;
                errors.Add($"{name}: {e.GetType().Name}: {e.Message}");
                OC2Modding.Log.LogWarning($"State snapshot section '{name}' failed:\n{e}");
            }
        }

        private static T Get<T>(FieldInfo field, object obj)
        {
            if (field == null || obj == null)
            {
                return default(T);
            }

            object value = field.GetValue(obj);
            return value is T ? (T)value : default(T);
        }

        /*
         * List the top-level parts of a recipe, keeping processing wrappers, e.g.
         *   ["CookingStep_Fry[Cooked](Potato)", "NuggetChicken"]
         * A plain composite root is the plate's contents, so its children are listed one per entry.
         */
        private static List<string> DescribeContents(AssembledDefinitionNode root, bool optional)
        {
            var parts = new List<string>();
            if (root == null)
            {
                return parts;
            }

            if (root.GetType() == typeof(CompositeAssembledNode))
            {
                var composite = (CompositeAssembledNode)root;
                var children = optional ? composite.m_optional : composite.m_composition;
                if (children != null)
                {
                    foreach (var child in children)
                    {
                        parts.Add(DescribeNode(child));
                    }
                }
            }
            else if (!optional)
            {
                parts.Add(DescribeNode(root));
            }

            return parts;
        }

        private static string DescribeNode(AssembledDefinitionNode node)
        {
            if (node == null)
            {
                return "null";
            }

            if (node is IngredientAssembledNode ingredient)
            {
                return NameOf(ingredient.m_ingriedientOrderNode);
            }

            if (node is ItemAssembledNode item)
            {
                return "Item:" + NameOf(item.m_itemOrderNode);
            }

            if (node is CookedCompositeAssembledNode cooked)
            {
                return $"{NameOf(cooked.m_cookingStep)}[{cooked.m_progress}]({DescribeChildren(cooked)})";
            }

            if (node is MixedCompositeAssembledNode mixed)
            {
                return $"Mixed[{mixed.m_progress}]({DescribeChildren(mixed)})";
            }

            if (node is CompositeAssembledNode composite)
            {
                return $"({DescribeChildren(composite)})";
            }

            return "<" + node.GetType().Name + ">";
        }

        private static string DescribeChildren(CompositeAssembledNode composite)
        {
            if (composite.m_composition == null)
            {
                return "";
            }

            var parts = new string[composite.m_composition.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                parts[i] = DescribeNode(composite.m_composition[i]);
            }

            return string.Join(" + ", parts);
        }

        private static string NameOf(object obj)
        {
            if (obj is UnityEngine.Object unityObj)
            {
                return unityObj == null ? null : unityObj.name; // Unity's overloaded null check
            }

            return obj == null ? null : obj.ToString();
        }

        private static float[] Pos(Component c)
        {
            return Vec(c.transform.position);
        }

        private static float[] Vec(Vector3 v)
        {
            return new float[] { R(v.x), R(v.y), R(v.z) };
        }

        private static float[] XZ(Vector3 v)
        {
            return new float[] { R(v.x), R(v.z) };
        }

        /* Network entity id: debug/reward bookkeeping only, never part of the observation */
        private static long EntityId(GameObject go)
        {
            var sync = go.GetComponent<ServerSynchroniserBase>();
            return sync == null ? -1 : (long)sync.GetEntityId();
        }

        private static float R(float value)
        {
            return Mathf.Round(value * 1000f) / 1000f;
        }
    }
}
