// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title  ARMGCTOPChain
 * @notice Blockchain layer integrated DIRECTLY INSIDE the ARMG-CTOP adaptive
 *         optimization algorithm. Every algorithmic decision is recorded on-chain
 *         in real time as the ARHS solver executes — NOT after the fact.
 *
 * @dev    This implements the blockchain architecture described in:
 *         "Adaptive Robust Green Capacitated Team Orienteering with
 *          Multi-Depot Flexibility and Low-Emission Zones" (Sayin, 2025)
 *
 *         The contract captures the full optimization state evolution:
 *
 *         1. Initial robust plan (from R-ALNS-RVND-SP)
 *         2. Each ARRIVAL EVENT: realized travel time + emissions revealed,
 *            uncertainty budgets shrunk using Bertsimas-Sim formulas (D1-D4)
 *         3. Each SERVICE-COMPLETION EVENT: realized demand, service time,
 *            reward revealed, budgets updated (D5-D7)
 *         4. Each RE-OPTIMIZATION: updated route suffix recorded on-chain
 *         5. Final realized solution
 *
 *         Fixed-point arithmetic: all fractional values multiplied by PRECISION (1e6)
 *         so Gamma=3.5 is stored as 3500000, consumption=0.625 as 625000.
 *
 *         Free platform: deploy on local Hardhat node (zero gas cost in dev).
 */
contract ARMGCTOPChain {

    // =========================================================================
    // CONSTANTS & PRECISION
    // =========================================================================

    /// @notice Fixed-point precision: 1e6. All Gamma budgets and consumptions
    ///         are multiplied by this factor before storing.
    uint256 public constant PRECISION = 1_000_000;

    // =========================================================================
    // ACCESS CONTROL
    // =========================================================================

    address public owner;
    mapping(address => bool) public authorisedSolvers;

    modifier onlyOwner() {
        require(msg.sender == owner, "Not owner");
        _;
    }

    modifier onlySolver() {
        require(
            msg.sender == owner || authorisedSolvers[msg.sender],
            "Not authorised solver"
        );
        _;
    }

    // =========================================================================
    // DATA STRUCTURES
    // =========================================================================

    /**
     * @notice Top-level record for one complete ARHS optimization run.
     *         Created when the solver starts; completed when execution finishes.
     */
    struct OptimizationRun {
        uint256 runId;
        uint256 numVehicles;
        uint256 numNodes;
        uint256 numDepots;
        uint256 startTimestamp;
        uint256 endTimestamp;
        bool    completed;
        uint256 totalRealizedReward;   // fixed-point * PRECISION
        uint256 totalRealizedEmissions; // fixed-point * PRECISION
        bool    allFeasible;
    }

    /**
     * @notice Uncertainty budget state for a vehicle at a point in time.
     *         All values are fixed-point (multiply real value by PRECISION).
     *         Follows the budget notation from the paper:
     *         Gamma^{pi,rem}, Gamma^{q,rem}_k, Gamma^{s,rem}_k,
     *         Gamma^{tau,rem}_k, Gamma^{x,rem}, Gamma^{l,rem}
     */
    struct BudgetState {
        uint256 gammaPiRem;    // reward uncertainty budget remaining
        uint256 gammaQRem;     // demand uncertainty budget remaining
        uint256 gammaSRem;     // service time uncertainty budget remaining
        uint256 gammaTauRem;   // travel time uncertainty budget remaining
        uint256 gammaXRem;     // baseline emissions uncertainty budget remaining
        uint256 gammaLRem;     // payload emissions uncertainty budget remaining
        uint256 snapshotBlock; // block number when this snapshot was taken
    }

    /**
     * @notice Resource state for a vehicle (remaining time, capacity, carbon).
     *         Fixed-point for fractional values.
     */
    struct ResourceState {
        uint256 remainingTime;     // seconds * PRECISION
        uint256 remainingCapacity; // kg * PRECISION
        uint256 remainingCarbonGlobal;  // gCO2e * PRECISION
        uint256 remainingCarbonZone;    // gCO2e * PRECISION
        uint256 currentNode;
    }

    /**
     * @notice A snapshot of a vehicle route plan at a specific moment.
     *         Stored when initial plan is made AND after each re-optimization.
     */
    struct RoutePlan {
        uint256   vehicleId;
        uint256[] nodeSequence;   // full planned route from current position to end depot
        bytes32   planHash;       // keccak256 of the full JSON payload (off-chain)
        uint256   nominalReward;  // expected reward * PRECISION
        uint256   nominalEmissions; // expected emissions * PRECISION
        uint256   timestamp;
        bool      isInitial;      // true = from robust baseline, false = re-optimized suffix
    }

    /**
     * @notice Arrival event: vehicle k arrives at node j from node i.
     *         Realized travel time and emissions become known.
     *         Budget shrinking applied (formulas D1-D4 from paper).
     */
    struct ArrivalEvent {
        uint256 runId;
        uint256 vehicleId;
        uint256 fromNode;
        uint256 toNode;
        // Realized values (fixed-point)
        uint256 realizedTravelTime;
        uint256 realizedBaselineEmissions;
        uint256 realizedPayloadEmissions;
        // Nominal values for comparison (fixed-point)
        uint256 nominalTravelTime;
        uint256 nominalBaselineEmissions;
        uint256 nominalPayloadEmissions;
        // Budget consumption (theta values from formula D1, D3 - fixed-point)
        uint256 thetaTau;   // normalized travel time deviation consumed
        uint256 thetaX;     // normalized baseline emissions deviation consumed
        uint256 thetaL;     // normalized payload emissions deviation consumed
        // Updated remaining budgets AFTER this event
        uint256 gammaTauRemAfter;
        uint256 gammaXRemAfter;
        uint256 gammaLRemAfter;
        uint256 timestamp;
    }

    /**
     * @notice Service-completion event: vehicle k finishes serving node i.
     *         Realized demand, service time, reward become known.
     *         Budget shrinking applied (formulas D5-D7 from paper).
     */
    struct ServiceEvent {
        uint256 runId;
        uint256 vehicleId;
        uint256 nodeId;
        // Realized values (fixed-point)
        uint256 realizedDemand;
        uint256 realizedServiceTime;
        uint256 realizedReward;
        // Nominal values
        uint256 nominalDemand;
        uint256 nominalServiceTime;
        uint256 nominalReward;
        // Budget consumption (theta values from formulas D5-D7 - fixed-point)
        uint256 thetaQ;    // demand deviation consumed
        uint256 thetaS;    // service time deviation consumed
        uint256 thetaPi;   // reward deviation consumed (downside)
        // Updated remaining budgets AFTER this event
        uint256 gammaQRemAfter;
        uint256 gammaSRemAfter;
        uint256 gammaPiRemAfter;
        uint256 timestamp;
    }

    /**
     * @notice Re-optimization record: triggered after an event.
     *         The remaining route suffix is re-optimized using reduced budgets.
     *         This is the core of ARHS — progressive de-conservatism.
     */
    struct ReoptimizationRecord {
        uint256 runId;
        uint256 vehicleId;
        uint256 currentNode;
        uint256 triggeringEventType; // 1 = arrival, 2 = service completion
        uint256 triggeringEventId;
        uint256[] oldSuffix;         // route before re-optimization
        uint256[] newSuffix;         // route after re-optimization
        bytes32 newSuffixHash;       // keccak256 of new suffix payload
        uint256 suffixImprovementBps; // improvement in basis points (reward)
        bool    suffixChanged;        // did the suffix actually change?
        uint256 timestamp;
    }

    // =========================================================================
    // STATE VARIABLES
    // =========================================================================

    uint256 private _runCounter;
    uint256 private _arrivalEventCounter;
    uint256 private _serviceEventCounter;
    uint256 private _reoptCounter;

    mapping(uint256 => OptimizationRun)         public runs;
    mapping(uint256 => mapping(uint256 => BudgetState))   public budgetStates;    // runId => vehicleId => latest budget
    mapping(uint256 => mapping(uint256 => ResourceState)) public resourceStates;  // runId => vehicleId => latest resource
    mapping(uint256 => mapping(uint256 => RoutePlan))     public routePlans;      // runId => vehicleId => latest plan
    mapping(uint256 => ArrivalEvent)            public arrivalEvents;
    mapping(uint256 => ServiceEvent)            public serviceEvents;
    mapping(uint256 => ReoptimizationRecord)    public reoptRecords;

    // Index: runId => list of arrival event IDs
    mapping(uint256 => uint256[]) public runArrivalEvents;
    // Index: runId => list of service event IDs
    mapping(uint256 => uint256[]) public runServiceEvents;
    // Index: runId => list of reopt record IDs
    mapping(uint256 => uint256[]) public runReoptRecords;

    // =========================================================================
    // EVENTS (on-chain audit trail — cheap gas, full history)
    // =========================================================================

    // --- Run lifecycle ---
    event OptimizationStarted(
        uint256 indexed runId,
        uint256 numVehicles,
        uint256 numNodes,
        uint256 numDepots,
        uint256 timestamp
    );

    event InitialRoutePlanned(
        uint256 indexed runId,
        uint256 indexed vehicleId,
        uint256[] nodeSequence,
        bytes32  planHash,
        uint256  nominalReward,
        uint256  timestamp
    );

    event OptimizationCompleted(
        uint256 indexed runId,
        uint256 totalRealizedReward,
        uint256 totalRealizedEmissions,
        bool    feasible,
        uint256 timestamp
    );

    // --- Event-driven execution ---

    /// @notice Fired when a vehicle arrives at a node (travel time + emissions revealed)
    event ArrivalRevealed(
        uint256 indexed runId,
        uint256 indexed vehicleId,
        uint256 fromNode,
        uint256 toNode,
        uint256 realizedTravelTime,
        uint256 nominalTravelTime,
        uint256 thetaTau,
        uint256 gammaTauRemAfter,
        uint256 thetaX,
        uint256 gammaXRemAfter,
        uint256 thetaL,
        uint256 gammaLRemAfter,
        uint256 timestamp
    );

    /// @notice Fired when service completes (demand, service time, reward revealed)
    event ServiceCompleted(
        uint256 indexed runId,
        uint256 indexed vehicleId,
        uint256 nodeId,
        uint256 realizedDemand,
        uint256 realizedServiceTime,
        uint256 realizedReward,
        uint256 thetaQ,
        uint256 gammaQRemAfter,
        uint256 thetaS,
        uint256 gammaSRemAfter,
        uint256 thetaPi,
        uint256 gammaPiRemAfter,
        uint256 timestamp
    );

    /// @notice Fired when suffix re-optimization is triggered
    event ReoptimizationTriggered(
        uint256 indexed runId,
        uint256 indexed vehicleId,
        uint256 currentNode,
        uint256 triggeringEventType,
        bool    suffixChanged,
        uint256 timestamp
    );

    /// @notice Fired when route suffix is updated after re-optimization
    event SuffixUpdated(
        uint256 indexed runId,
        uint256 indexed vehicleId,
        uint256[] newSuffix,
        bytes32  newSuffixHash,
        uint256  improvementBps,
        uint256  timestamp
    );

    /// @notice Fired when a vehicle's resource state changes
    event ResourceStateUpdated(
        uint256 indexed runId,
        uint256 indexed vehicleId,
        uint256 remainingTime,
        uint256 remainingCapacity,
        uint256 remainingCarbonGlobal,
        uint256 currentNode,
        uint256 timestamp
    );

    // =========================================================================
    // CONSTRUCTOR
    // =========================================================================

    constructor() {
        owner = msg.sender;
    }

    // =========================================================================
    // ACCESS CONTROL
    // =========================================================================

    function addSolver(address solver) external onlyOwner {
        require(solver != address(0), "Zero address");
        authorisedSolvers[solver] = true;
    }

    function removeSolver(address solver) external onlyOwner {
        authorisedSolvers[solver] = false;
    }

    // =========================================================================
    // RUN MANAGEMENT
    // =========================================================================

    /**
     * @notice Start a new ARHS optimization run.
     * @param numVehicles  Number of vehicles in the fleet.
     * @param numNodes     Number of customer locations.
     * @param numDepots    Number of depots.
     * @return runId       Auto-incremented run identifier.
     */
    function startRun(
        uint256 numVehicles,
        uint256 numNodes,
        uint256 numDepots
    )
        external
        onlySolver
        returns (uint256 runId)
    {
        require(numVehicles > 0, "Need at least 1 vehicle");
        require(numNodes > 0,    "Need at least 1 node");
        require(numDepots > 0,   "Need at least 1 depot");

        runId = ++_runCounter;

        runs[runId] = OptimizationRun({
            runId:                  runId,
            numVehicles:            numVehicles,
            numNodes:               numNodes,
            numDepots:              numDepots,
            startTimestamp:         block.timestamp,
            endTimestamp:           0,
            completed:              false,
            totalRealizedReward:    0,
            totalRealizedEmissions: 0,
            allFeasible:            false
        });

        emit OptimizationStarted(runId, numVehicles, numNodes, numDepots, block.timestamp);
    }

    /**
     * @notice Set the initial uncertainty budgets for a vehicle (before execution starts).
     *         Called once per vehicle after startRun(), before any events.
     *         All budget values must be pre-multiplied by PRECISION.
     */
    function setInitialBudgets(
        uint256 runId,
        uint256 vehicleId,
        uint256 gammaPi,
        uint256 gammaQ,
        uint256 gammaS,
        uint256 gammaTau,
        uint256 gammaX,
        uint256 gammaL
    )
        external
        onlySolver
    {
        _requireRunActive(runId);
        budgetStates[runId][vehicleId] = BudgetState({
            gammaPiRem:    gammaPi,
            gammaQRem:     gammaQ,
            gammaSRem:     gammaS,
            gammaTauRem:   gammaTau,
            gammaXRem:     gammaX,
            gammaLRem:     gammaL,
            snapshotBlock: block.number
        });
    }

    /**
     * @notice Set the initial resource state for a vehicle.
     *         Called once per vehicle before execution.
     *         All values pre-multiplied by PRECISION.
     */
    function setInitialResources(
        uint256 runId,
        uint256 vehicleId,
        uint256 timeLimit,
        uint256 capacity,
        uint256 carbonGlobal,
        uint256 carbonZone,
        uint256 startNode
    )
        external
        onlySolver
    {
        _requireRunActive(runId);
        resourceStates[runId][vehicleId] = ResourceState({
            remainingTime:          timeLimit,
            remainingCapacity:      capacity,
            remainingCarbonGlobal:  carbonGlobal,
            remainingCarbonZone:    carbonZone,
            currentNode:            startNode
        });
    }

    /**
     * @notice Log the initial robust route plan for a vehicle.
     *         This is the plan produced by R-ALNS-RVND-SP before departure.
     */
    function logInitialRoute(
        uint256          runId,
        uint256          vehicleId,
        uint256[] calldata nodeSequence,
        bytes32          planHash,
        uint256          nominalReward,
        uint256          nominalEmissions
    )
        external
        onlySolver
    {
        _requireRunActive(runId);
        require(nodeSequence.length >= 2, "Route needs at least 2 nodes");

        routePlans[runId][vehicleId] = RoutePlan({
            vehicleId:        vehicleId,
            nodeSequence:     nodeSequence,
            planHash:         planHash,
            nominalReward:    nominalReward,
            nominalEmissions: nominalEmissions,
            timestamp:        block.timestamp,
            isInitial:        true
        });

        emit InitialRoutePlanned(
            runId, vehicleId, nodeSequence, planHash, nominalReward, block.timestamp
        );
    }

    // =========================================================================
    // EVENT-DRIVEN EXECUTION: ARRIVAL EVENTS
    // =========================================================================

    /**
     * @notice Log an arrival event: vehicle k arrives at toNode from fromNode.
     *         Realized travel time and emissions become known.
     *         Applies budget shrinking formulas D1-D4 from the paper.
     *
     *         Formula D1: theta_tau = [(tau_realized - tau_nominal) / delta_tau]+
     *         Formula D2: Gamma_tau_rem = max(0, Gamma_tau_rem - theta_tau)
     *         Formula D3: theta_x, theta_l  (emissions analogues)
     *         Formula D4: Gamma_x_rem, Gamma_l_rem updated
     *
     *         All delta values must be non-zero to avoid division (checked in Python).
     *         All values are pre-multiplied by PRECISION.
     *
     * @return eventId  The ID of the arrival event record.
     */
    function logArrivalEvent(
        uint256 runId,
        uint256 vehicleId,
        uint256 fromNode,
        uint256 toNode,
        // Realized values (fixed-point)
        uint256 realizedTravelTime,
        uint256 realizedBaselineEmissions,
        uint256 realizedPayloadEmissions,
        // Nominal values (fixed-point)
        uint256 nominalTravelTime,
        uint256 nominalBaselineEmissions,
        uint256 nominalPayloadEmissions,
        // Pre-computed budget consumptions from Python (fixed-point)
        uint256 thetaTau,
        uint256 thetaX,
        uint256 thetaL,
        // Remaining time consumed on this arc (fixed-point)
        uint256 timeConsumed,
        // Carbon consumed on this arc (fixed-point)
        uint256 carbonConsumedGlobal,
        uint256 carbonConsumedZone
    )
        external
        onlySolver
        returns (uint256 eventId)
    {
        _requireRunActive(runId);

        // Apply budget shrinking (formulas D2, D4)
        BudgetState storage bs = budgetStates[runId][vehicleId];
        uint256 newGammaTau = bs.gammaTauRem > thetaTau ? bs.gammaTauRem - thetaTau : 0;
        uint256 newGammaX   = bs.gammaXRem   > thetaX   ? bs.gammaXRem   - thetaX   : 0;
        uint256 newGammaL   = bs.gammaLRem   > thetaL   ? bs.gammaLRem   - thetaL   : 0;

        bs.gammaTauRem = newGammaTau;
        bs.gammaXRem   = newGammaX;
        bs.gammaLRem   = newGammaL;
        bs.snapshotBlock = block.number;

        // Update resource state
        ResourceState storage rs = resourceStates[runId][vehicleId];
        rs.remainingTime = rs.remainingTime > timeConsumed ? rs.remainingTime - timeConsumed : 0;
        rs.remainingCarbonGlobal = rs.remainingCarbonGlobal > carbonConsumedGlobal
            ? rs.remainingCarbonGlobal - carbonConsumedGlobal : 0;
        rs.remainingCarbonZone = rs.remainingCarbonZone > carbonConsumedZone
            ? rs.remainingCarbonZone - carbonConsumedZone : 0;
        rs.currentNode = toNode;

        // Store event record
        eventId = ++_arrivalEventCounter;
        arrivalEvents[eventId] = ArrivalEvent({
            runId:                      runId,
            vehicleId:                  vehicleId,
            fromNode:                   fromNode,
            toNode:                     toNode,
            realizedTravelTime:         realizedTravelTime,
            realizedBaselineEmissions:  realizedBaselineEmissions,
            realizedPayloadEmissions:   realizedPayloadEmissions,
            nominalTravelTime:          nominalTravelTime,
            nominalBaselineEmissions:   nominalBaselineEmissions,
            nominalPayloadEmissions:    nominalPayloadEmissions,
            thetaTau:                   thetaTau,
            thetaX:                     thetaX,
            thetaL:                     thetaL,
            gammaTauRemAfter:           newGammaTau,
            gammaXRemAfter:             newGammaX,
            gammaLRemAfter:             newGammaL,
            timestamp:                  block.timestamp
        });
        runArrivalEvents[runId].push(eventId);

        emit ArrivalRevealed(
            runId, vehicleId, fromNode, toNode,
            realizedTravelTime, nominalTravelTime,
            thetaTau, newGammaTau,
            thetaX, newGammaX,
            thetaL, newGammaL,
            block.timestamp
        );

        emit ResourceStateUpdated(
            runId, vehicleId,
            rs.remainingTime, rs.remainingCapacity,
            rs.remainingCarbonGlobal, rs.currentNode,
            block.timestamp
        );
    }

    // =========================================================================
    // EVENT-DRIVEN EXECUTION: SERVICE COMPLETION EVENTS
    // =========================================================================

    /**
     * @notice Log a service completion event: vehicle k finishes serving nodeId.
     *         Realized demand, service time, reward become known.
     *         Applies budget shrinking formulas D5-D7 from the paper.
     *
     *         Formula D5: theta_q, theta_s (demand and service time)
     *         Formula D6: Gamma_q_rem, Gamma_s_rem updated
     *         Formula D7: theta_pi = [(pi_nominal - pi_realized) / delta_pi]+
     *                     (reward is downside: budget consumed when BELOW nominal)
     *
     *         All values pre-multiplied by PRECISION.
     *
     * @return eventId  The ID of the service event record.
     */
    function logServiceCompletion(
        uint256 runId,
        uint256 vehicleId,
        uint256 nodeId,
        // Realized values (fixed-point)
        uint256 realizedDemand,
        uint256 realizedServiceTime,
        uint256 realizedReward,
        // Nominal values (fixed-point)
        uint256 nominalDemand,
        uint256 nominalServiceTime,
        uint256 nominalReward,
        // Pre-computed budget consumptions (fixed-point)
        uint256 thetaQ,
        uint256 thetaS,
        uint256 thetaPi
    )
        external
        onlySolver
        returns (uint256 eventId)
    {
        _requireRunActive(runId);

        // Apply budget shrinking (formulas D6, D7)
        BudgetState storage bs = budgetStates[runId][vehicleId];
        uint256 newGammaQ  = bs.gammaQRem  > thetaQ  ? bs.gammaQRem  - thetaQ  : 0;
        uint256 newGammaS  = bs.gammaSRem  > thetaS  ? bs.gammaSRem  - thetaS  : 0;
        uint256 newGammaPi = bs.gammaPiRem > thetaPi ? bs.gammaPiRem - thetaPi : 0;

        bs.gammaQRem  = newGammaQ;
        bs.gammaSRem  = newGammaS;
        bs.gammaPiRem = newGammaPi;
        bs.snapshotBlock = block.number;

        // Update resource state (formula D8)
        ResourceState storage rs = resourceStates[runId][vehicleId];
        rs.remainingTime     = rs.remainingTime     > realizedServiceTime ? rs.remainingTime     - realizedServiceTime : 0;
        rs.remainingCapacity = rs.remainingCapacity > realizedDemand      ? rs.remainingCapacity - realizedDemand      : 0;

        // Store event record
        eventId = ++_serviceEventCounter;
        serviceEvents[eventId] = ServiceEvent({
            runId:               runId,
            vehicleId:           vehicleId,
            nodeId:              nodeId,
            realizedDemand:      realizedDemand,
            realizedServiceTime: realizedServiceTime,
            realizedReward:      realizedReward,
            nominalDemand:       nominalDemand,
            nominalServiceTime:  nominalServiceTime,
            nominalReward:       nominalReward,
            thetaQ:              thetaQ,
            thetaS:              thetaS,
            thetaPi:             thetaPi,
            gammaQRemAfter:      newGammaQ,
            gammaSRemAfter:      newGammaS,
            gammaPiRemAfter:     newGammaPi,
            timestamp:           block.timestamp
        });
        runServiceEvents[runId].push(eventId);

        emit ServiceCompleted(
            runId, vehicleId, nodeId,
            realizedDemand, realizedServiceTime, realizedReward,
            thetaQ, newGammaQ,
            thetaS, newGammaS,
            thetaPi, newGammaPi,
            block.timestamp
        );

        emit ResourceStateUpdated(
            runId, vehicleId,
            rs.remainingTime, rs.remainingCapacity,
            rs.remainingCarbonGlobal, rs.currentNode,
            block.timestamp
        );
    }

    // =========================================================================
    // RE-OPTIMIZATION LOGGING
    // =========================================================================

    /**
     * @notice Log a suffix re-optimization triggered after an event.
     *         This is called every time ARHS re-optimizes the remaining route.
     *         Records old suffix, new suffix, and whether it actually changed.
     *
     * @return reoptId  The ID of the re-optimization record.
     */
    function logReoptimization(
        uint256          runId,
        uint256          vehicleId,
        uint256          currentNode,
        uint256          triggeringEventType,  // 1=arrival, 2=service
        uint256          triggeringEventId,
        uint256[] calldata oldSuffix,
        uint256[] calldata newSuffix,
        bytes32          newSuffixHash,
        uint256          suffixImprovementBps,
        bool             suffixChanged
    )
        external
        onlySolver
        returns (uint256 reoptId)
    {
        _requireRunActive(runId);

        reoptId = ++_reoptCounter;
        reoptRecords[reoptId] = ReoptimizationRecord({
            runId:                runId,
            vehicleId:            vehicleId,
            currentNode:          currentNode,
            triggeringEventType:  triggeringEventType,
            triggeringEventId:    triggeringEventId,
            oldSuffix:            oldSuffix,
            newSuffix:            newSuffix,
            newSuffixHash:        newSuffixHash,
            suffixImprovementBps: suffixImprovementBps,
            suffixChanged:        suffixChanged,
            timestamp:            block.timestamp
        });
        runReoptRecords[runId].push(reoptId);

        // Update stored route plan if suffix changed
        if (suffixChanged) {
            routePlans[runId][vehicleId].nodeSequence = newSuffix;
            routePlans[runId][vehicleId].planHash     = newSuffixHash;
            routePlans[runId][vehicleId].timestamp    = block.timestamp;
            routePlans[runId][vehicleId].isInitial    = false;

            emit SuffixUpdated(
                runId, vehicleId, newSuffix, newSuffixHash,
                suffixImprovementBps, block.timestamp
            );
        }

        emit ReoptimizationTriggered(
            runId, vehicleId, currentNode,
            triggeringEventType, suffixChanged, block.timestamp
        );
    }

    // =========================================================================
    // COMPLETE RUN
    // =========================================================================

    /**
     * @notice Mark an optimization run as complete.
     *         Records final realized reward and emissions.
     *         All values pre-multiplied by PRECISION.
     */
    function completeRun(
        uint256 runId,
        uint256 totalRealizedReward,
        uint256 totalRealizedEmissions,
        bool    feasible
    )
        external
        onlySolver
    {
        _requireRunActive(runId);
        OptimizationRun storage r = runs[runId];
        r.completed              = true;
        r.endTimestamp           = block.timestamp;
        r.totalRealizedReward    = totalRealizedReward;
        r.totalRealizedEmissions = totalRealizedEmissions;
        r.allFeasible            = feasible;

        emit OptimizationCompleted(
            runId, totalRealizedReward, totalRealizedEmissions,
            feasible, block.timestamp
        );
    }

    // =========================================================================
    // VIEW HELPERS
    // =========================================================================

    function getRunArrivalEvents(uint256 runId) external view returns (uint256[] memory) {
        return runArrivalEvents[runId];
    }

    function getRunServiceEvents(uint256 runId) external view returns (uint256[] memory) {
        return runServiceEvents[runId];
    }

    function getRunReoptRecords(uint256 runId) external view returns (uint256[] memory) {
        return runReoptRecords[runId];
    }

    function getRoutePlanSequence(uint256 runId, uint256 vehicleId)
        external view returns (uint256[] memory)
    {
        return routePlans[runId][vehicleId].nodeSequence;
    }

    function getOldSuffix(uint256 reoptId) external view returns (uint256[] memory) {
        return reoptRecords[reoptId].oldSuffix;
    }

    function getNewSuffix(uint256 reoptId) external view returns (uint256[] memory) {
        return reoptRecords[reoptId].newSuffix;
    }

    function totalRuns()         external view returns (uint256) { return _runCounter; }
    function totalArrivalEvents() external view returns (uint256) { return _arrivalEventCounter; }
    function totalServiceEvents() external view returns (uint256) { return _serviceEventCounter; }
    function totalReoptRecords()  external view returns (uint256) { return _reoptCounter; }

    // =========================================================================
    // INTERNAL
    // =========================================================================

    function _requireRunActive(uint256 runId) internal view {
        require(runs[runId].runId != 0,   "Run not found");
        require(!runs[runId].completed,   "Run already completed");
    }
}
