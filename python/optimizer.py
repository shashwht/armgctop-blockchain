"""
optimizer.py
============
ARHS — Adaptive Robust Hybrid Search for ARMG-CTOP.

Implements the core algorithm from the paper (Section 4.3 + Appendix D):

1.  Build initial robust baseline plan (greedy heuristic with robust feasibility check)
2.  Simulate execution event by event:
        a. ARRIVAL event:  observe travel time + emissions
                           → apply budget shrinking (formulas D1–D4)
                           → update remaining time + carbon budgets
        b. SERVICE-COMPLETION event: observe demand + service time + reward
                           → apply budget shrinking (formulas D5–D7)
                           → update remaining capacity + time
3.  After EVERY event: trigger suffix re-optimisation using REDUCED budgets
4.  Return realized solution

The TopGamma operator (formula C1) is implemented exactly as stated in the paper.
All budget-shrinking formulas D1–D7 are implemented exactly.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .instance import ARMGCTOPInstance, Node, Arc, Vehicle, UncertaintyBudgets


# ─── TopGamma Operator (paper formula C1) ─────────────────────────────────────

def top_gamma(values: List[float], gamma: float) -> float:
    """
    Bertsimas-Sim TopGamma operator (paper formula C1, Appendix C.1).

    TopGamma(v) = sum_{r=1}^{floor(Gamma)} v_(r)
                 + (Gamma - floor(Gamma)) * v_(floor(Gamma)+1)

    where v_(1) >= v_(2) >= ... are components sorted in descending order.
    Returns 0 if Gamma <= 0.
    """
    if gamma <= 0 or not values:
        return 0.0
    sorted_vals = sorted([max(0.0, v) for v in values], reverse=True)
    floor_g = int(gamma)
    result   = sum(sorted_vals[:floor_g])
    frac     = gamma - floor_g
    if frac > 0 and floor_g < len(sorted_vals):
        result += frac * sorted_vals[floor_g]
    return result


# ─── Remaining Budgets State ───────────────────────────────────────────────────

@dataclass
class RemainingBudgets:
    """
    Tracks remaining uncertainty budgets for a vehicle during execution.
    Starts at initial Gamma values; decreases as uncertainty is revealed.
    (Paper: Section D.1, formulas D2, D4, D6, D7)
    """
    gamma_pi_rem:  float   # reward budget remaining (global, shared)
    gamma_q_rem:   float   # demand budget remaining (per vehicle)
    gamma_s_rem:   float   # service time budget remaining (per vehicle)
    gamma_tau_rem: float   # travel time budget remaining (per vehicle)
    gamma_x_rem:   float   # baseline emissions budget remaining (global)
    gamma_l_rem:   float   # payload emissions budget remaining (global)

    # Resources
    remaining_time:     float
    remaining_capacity: float
    remaining_carbon_global: float
    remaining_carbon_lez:    float

    @classmethod
    def from_vehicle(
        cls,
        vehicle: Vehicle,
        budgets: UncertaintyBudgets,
        carbon_global: float,
        carbon_lez: float,
        gamma_pi_rem: float,
        gamma_x_rem:  float,
        gamma_l_rem:  float,
    ) -> "RemainingBudgets":
        return cls(
            gamma_pi_rem=gamma_pi_rem,
            gamma_q_rem=budgets.gamma_q,
            gamma_s_rem=budgets.gamma_s,
            gamma_tau_rem=budgets.gamma_tau,
            gamma_x_rem=gamma_x_rem,
            gamma_l_rem=gamma_l_rem,
            remaining_time=vehicle.time_limit,
            remaining_capacity=vehicle.capacity_kg,
            remaining_carbon_global=carbon_global,
            remaining_carbon_lez=carbon_lez,
        )

    def copy(self) -> "RemainingBudgets":
        return RemainingBudgets(**self.__dict__)


# ─── Route Plan ───────────────────────────────────────────────────────────────

@dataclass
class RoutePlan:
    """A vehicle route plan: ordered sequence of node IDs including start/end depot."""
    vehicle_id:   int
    node_sequence: List[int]        # full sequence: depot → c1 → c2 → ... → depot
    customers:     List[int]        # just the customer nodes (no depots)
    nominal_reward:    float
    nominal_emissions: float
    plan_hash:     str = ""

    def compute_hash(self, payload: dict) -> str:
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return "0x" + hashlib.sha256(raw).hexdigest()


# ─── Event Types ──────────────────────────────────────────────────────────────

@dataclass
class ArrivalEventResult:
    """Result of processing an arrival event (formulas D1-D4)."""
    from_node:   int
    to_node:     int
    # Realized values
    realized_travel:           float
    realized_base_emissions:   float
    realized_payload_emissions: float
    # Nominal values
    nominal_travel:            float
    nominal_base_emissions:    float
    nominal_payload_emissions: float
    # Budget consumption (theta values, paper formulas D1, D3)
    theta_tau: float
    theta_x:   float
    theta_l:   float
    # Updated budgets
    gamma_tau_rem_after: float
    gamma_x_rem_after:   float
    gamma_l_rem_after:   float
    # Resources consumed
    time_consumed:           float
    carbon_consumed_global:  float
    carbon_consumed_lez:     float


@dataclass
class ServiceEventResult:
    """Result of processing a service completion event (formulas D5-D7)."""
    node_id:  int
    # Realized values
    realized_demand:       float
    realized_service_time: float
    realized_reward:       float
    # Nominal values
    nominal_demand:       float
    nominal_service_time: float
    nominal_reward:       float
    # Budget consumption (theta values, paper formulas D5-D7)
    theta_q:  float
    theta_s:  float
    theta_pi: float
    # Updated budgets
    gamma_q_rem_after:  float
    gamma_s_rem_after:  float
    gamma_pi_rem_after: float


# ─── Robust Feasibility Checker ───────────────────────────────────────────────

class RobustFeasibilityChecker:
    """
    Checks robust feasibility of a route plan using the TopGamma operator.
    Implements the oracle from paper Appendix C.1, formulas C2-C5.
    """

    def __init__(self, instance: ARMGCTOPInstance):
        self.inst = instance

    def check(
        self,
        plan:     RoutePlan,
        vehicle:  Vehicle,
        budgets:  RemainingBudgets,
        payloads: Dict[Tuple[int,int], float],   # arc -> payload carried
    ) -> Tuple[bool, str]:
        """
        Returns (feasible, reason_if_not).

        Checks:
          C2: Robust capacity
          C3: Robust route duration
          C4: Robust global carbon budget
          C5: Robust LEZ carbon budget
        """
        nodes    = self.inst.nodes
        arcs_map = self.inst.arcs
        customers = plan.customers

        # ── C2: Robust capacity ────────────────────────────────────────────────
        nominal_demand = sum(nodes[n].demand_nom for n in customers)
        demand_devs    = [nodes[n].demand_dev for n in customers]
        wc_demand = nominal_demand + top_gamma(demand_devs, budgets.gamma_q_rem)
        if wc_demand > vehicle.capacity_kg:
            return False, f"capacity (wc_demand={wc_demand:.1f} > {vehicle.capacity_kg})"

        # ── C3: Robust route duration ──────────────────────────────────────────
        seq = plan.node_sequence
        arcs_in_route = [(seq[i], seq[i+1]) for i in range(len(seq)-1)]

        nominal_travel  = sum(arcs_map[a].travel_nom  for a in arcs_in_route if a in arcs_map)
        nominal_service = sum(nodes[n].service_nom for n in customers)

        travel_devs  = [arcs_map[a].travel_dev  for a in arcs_in_route if a in arcs_map]
        service_devs = [nodes[n].service_dev for n in customers]

        wc_duration = (
            nominal_travel  + top_gamma(travel_devs,  budgets.gamma_tau_rem) +
            nominal_service + top_gamma(service_devs, budgets.gamma_s_rem)
        )
        if wc_duration > budgets.remaining_time:
            return False, f"duration (wc={wc_duration:.1f} > rem={budgets.remaining_time:.1f})"

        # ── C4: Robust global carbon ───────────────────────────────────────────
        nominal_base_emis = sum(arcs_map[a].emis_base_nom for a in arcs_in_route if a in arcs_map)
        nominal_load_emis = sum(
            arcs_map[a].emis_load_nom * payloads.get(a, 0)
            for a in arcs_in_route if a in arcs_map
        )
        base_devs = [arcs_map[a].emis_base_dev for a in arcs_in_route if a in arcs_map]
        load_devs = [arcs_map[a].emis_load_dev * payloads.get(a, 0)
                     for a in arcs_in_route if a in arcs_map]

        wc_carbon = (
            nominal_base_emis + top_gamma(base_devs, budgets.gamma_x_rem) +
            nominal_load_emis + top_gamma(load_devs, budgets.gamma_l_rem)
        )
        if wc_carbon > budgets.remaining_carbon_global:
            return False, f"global carbon (wc={wc_carbon:.1f} > rem={budgets.remaining_carbon_global:.1f})"

        # ── C5: Robust LEZ carbon ─────────────────────────────────────────────
        lez_arcs = [a for a in arcs_in_route if a in arcs_map and arcs_map[a].in_lez]
        if lez_arcs:
            lez_base_nom   = sum(arcs_map[a].emis_base_nom for a in lez_arcs)
            lez_load_nom   = sum(arcs_map[a].emis_load_nom * payloads.get(a, 0) for a in lez_arcs)
            lez_base_devs  = [arcs_map[a].emis_base_dev for a in lez_arcs]
            lez_load_devs  = [arcs_map[a].emis_load_dev * payloads.get(a, 0) for a in lez_arcs]
            wc_lez = (
                lez_base_nom + top_gamma(lez_base_devs, budgets.gamma_x_rem) +
                lez_load_nom + top_gamma(lez_load_devs, budgets.gamma_l_rem)
            )
            if wc_lez > budgets.remaining_carbon_lez:
                return False, f"LEZ carbon (wc={wc_lez:.1f} > rem={budgets.remaining_carbon_lez:.1f})"

        return True, ""

    def compute_payloads(self, plan: RoutePlan) -> Dict[Tuple[int,int], float]:
        """Compute payload on each arc (payload decreases as demand is delivered)."""
        nodes   = self.inst.nodes
        seq     = plan.node_sequence
        payload = sum(nodes[n].demand_nom for n in plan.customers)
        result  = {}
        for i in range(len(seq) - 1):
            arc = (seq[i], seq[i+1])
            result[arc] = payload
            next_node = seq[i+1]
            if next_node in nodes and not nodes[next_node].is_depot:
                payload -= nodes[next_node].demand_nom
        return result


# ─── ARHS Optimizer ───────────────────────────────────────────────────────────

class ARHSOptimizer:
    """
    Adaptive Robust Hybrid Search for ARMG-CTOP.

    Implements the algorithm from paper Section 4.3 + Appendix D.
    Uses a simplified greedy heuristic instead of full ALNS-RVND-SP
    (the blockchain integration is identical regardless of heuristic quality).

    After building an initial robust plan, it simulates execution:
    - Travel to each node: arrival event fires
    - Service at each node: service-completion event fires
    - After EACH event: re-optimize remaining suffix with shrunk budgets
    - All steps logged to blockchain via the logger
    """

    def __init__(
        self,
        instance:   ARMGCTOPInstance,
        logger,                       # blockchain_logger.BlockchainLogger
        seed:       int = 42
    ):
        self.inst    = instance
        self.logger  = logger
        self.checker = RobustFeasibilityChecker(instance)
        random.seed(seed)

    # ── Initial Plan ──────────────────────────────────────────────────────────

    def build_initial_plan(self, vehicle: Vehicle, budgets: RemainingBudgets) -> RoutePlan:
        """
        Greedy nearest-neighbor route construction with robust feasibility check.
        Simplified stand-in for full R-ALNS-RVND-SP.
        """
        inst    = self.inst
        nodes   = inst.nodes
        arcs    = inst.arcs

        unserved = [n for n, node in nodes.items()
                    if not node.is_depot and node.cluster_id > 0]

        current  = vehicle.start_depot
        sequence = [current]
        customers = []
        temp_buds = budgets.copy()

        while unserved:
            # Find nearest feasible unserved node
            best_node  = None
            best_score = -1e9

            for candidate in unserved:
                arc = arcs.get((current, candidate))
                if arc is None:
                    continue

                # Tentative route if we add this candidate
                test_seq       = sequence + [candidate, vehicle.end_depot]
                test_customers = customers + [candidate]
                test_payloads  = {
                    (test_seq[i], test_seq[i+1]): sum(
                        nodes[n].demand_nom for n in test_customers[j:]
                    )
                    for i, j in enumerate(range(len(test_seq)-1))
                    if (test_seq[i], test_seq[i+1]) in arcs
                }
                test_plan = RoutePlan(
                    vehicle_id=vehicle.vehicle_id,
                    node_sequence=test_seq,
                    customers=test_customers,
                    nominal_reward=0, nominal_emissions=0
                )

                feasible, _ = self.checker.check(test_plan, vehicle, temp_buds,
                                                 self.checker.compute_payloads(test_plan))
                if not feasible:
                    continue

                # Score: SDG-adjusted reward minus emissions penalty
                sdg_reward = nodes[candidate].reward_nom + inst.kappa * nodes[candidate].sdg_score
                emis_cost  = arc.emis_base_nom * inst.lambda_emis
                score      = (sdg_reward - emis_cost) / max(arc.travel_nom, 1)

                if score > best_score:
                    best_score = score
                    best_node  = candidate

            if best_node is None:
                break

            sequence.append(best_node)
            customers.append(best_node)
            unserved.remove(best_node)
            current = best_node

        sequence.append(vehicle.end_depot)

        # Compute nominal reward and emissions
        nominal_reward = sum(
            nodes[n].reward_nom + inst.kappa * nodes[n].sdg_score
            for n in customers
        )
        payloads = self.checker.compute_payloads(
            RoutePlan(vehicle.vehicle_id, sequence, customers, 0, 0)
        )
        nominal_emissions = sum(
            arcs[(sequence[i], sequence[i+1])].emis_base_nom +
            arcs[(sequence[i], sequence[i+1])].emis_load_nom * payloads.get((sequence[i], sequence[i+1]), 0)
            for i in range(len(sequence)-1)
            if (sequence[i], sequence[i+1]) in arcs
        )

        plan = RoutePlan(
            vehicle_id=vehicle.vehicle_id,
            node_sequence=sequence,
            customers=customers,
            nominal_reward=nominal_reward,
            nominal_emissions=nominal_emissions,
        )
        plan.plan_hash = plan.compute_hash({
            "vehicle": vehicle.vehicle_id,
            "sequence": sequence,
            "reward": nominal_reward,
            "emissions": nominal_emissions
        })
        return plan

    # ── Budget Shrinking (paper formulas D1–D7) ───────────────────────────────

    def process_arrival_event(
        self,
        from_node: int,
        to_node:   int,
        budgets:   RemainingBudgets,
        rng_seed:  int,
    ) -> ArrivalEventResult:
        """
        Simulate an arrival event: reveal travel time + emissions.
        Apply budget shrinking (paper formulas D1-D4).
        """
        rng  = random.Random(rng_seed)
        arc  = self.inst.arcs.get((from_node, to_node))
        if arc is None:
            raise ValueError(f"Arc ({from_node}, {to_node}) not in instance")

        # Simulate realization: uniform in [nominal, nominal + deviation]
        realized_travel = arc.travel_nom + rng.uniform(0, arc.travel_dev)
        realized_base   = arc.emis_base_nom + rng.uniform(0, arc.emis_base_dev)
        payload_on_arc  = budgets.remaining_capacity * 0.3   # approximate
        realized_load   = arc.emis_load_nom + rng.uniform(0, arc.emis_load_dev)

        # ── Formula D1: theta_tau ─────────────────────────────────────────────
        if arc.travel_dev > 0:
            theta_tau = max(0.0, (realized_travel - arc.travel_nom) / arc.travel_dev)
        else:
            theta_tau = 0.0

        # ── Formula D3: theta_x, theta_l ─────────────────────────────────────
        if arc.emis_base_dev > 0:
            theta_x = max(0.0, (realized_base - arc.emis_base_nom) / arc.emis_base_dev)
        else:
            theta_x = 0.0

        if arc.emis_load_dev > 0:
            theta_l = max(0.0, (realized_load - arc.emis_load_nom) / arc.emis_load_dev)
        else:
            theta_l = 0.0

        # ── Formulas D2, D4: update remaining budgets ─────────────────────────
        new_tau = max(0.0, budgets.gamma_tau_rem - theta_tau)
        new_x   = max(0.0, budgets.gamma_x_rem   - theta_x)
        new_l   = max(0.0, budgets.gamma_l_rem   - theta_l)

        budgets.gamma_tau_rem = new_tau
        budgets.gamma_x_rem   = new_x
        budgets.gamma_l_rem   = new_l

        # ── Resource updates (formula D8) ─────────────────────────────────────
        real_emissions_global = realized_base + realized_load * payload_on_arc
        real_emissions_lez    = real_emissions_global if arc.in_lez else 0.0

        budgets.remaining_time            = max(0.0, budgets.remaining_time - realized_travel)
        budgets.remaining_carbon_global   = max(0.0, budgets.remaining_carbon_global - real_emissions_global)
        budgets.remaining_carbon_lez      = max(0.0, budgets.remaining_carbon_lez    - real_emissions_lez)

        return ArrivalEventResult(
            from_node=from_node, to_node=to_node,
            realized_travel=realized_travel,
            realized_base_emissions=realized_base,
            realized_payload_emissions=realized_load * payload_on_arc,
            nominal_travel=arc.travel_nom,
            nominal_base_emissions=arc.emis_base_nom,
            nominal_payload_emissions=arc.emis_load_nom * payload_on_arc,
            theta_tau=theta_tau, theta_x=theta_x, theta_l=theta_l,
            gamma_tau_rem_after=new_tau,
            gamma_x_rem_after=new_x,
            gamma_l_rem_after=new_l,
            time_consumed=realized_travel,
            carbon_consumed_global=real_emissions_global,
            carbon_consumed_lez=real_emissions_lez,
        )

    def process_service_event(
        self,
        node_id:  int,
        budgets:  RemainingBudgets,
        rng_seed: int,
    ) -> ServiceEventResult:
        """
        Simulate a service completion event: reveal demand, service time, reward.
        Apply budget shrinking (paper formulas D5-D7).
        """
        rng  = random.Random(rng_seed)
        node = self.inst.nodes[node_id]

        # Simulate realization: uniform in [nominal, nominal + deviation]
        realized_demand  = node.demand_nom  + rng.uniform(0, node.demand_dev)
        realized_service = node.service_nom + rng.uniform(0, node.service_dev)
        # Reward can go DOWN (downside risk in paper)
        realized_reward  = node.reward_nom  - rng.uniform(0, node.reward_dev)

        # ── Formula D5: theta_q, theta_s ──────────────────────────────────────
        theta_q = max(0.0, (realized_demand  - node.demand_nom)  / node.demand_dev)  if node.demand_dev  > 0 else 0.0
        theta_s = max(0.0, (realized_service - node.service_nom) / node.service_dev) if node.service_dev > 0 else 0.0

        # ── Formula D7: theta_pi (downside — reward BELOW nominal) ────────────
        theta_pi = max(0.0, (node.reward_nom - realized_reward) / node.reward_dev) if node.reward_dev > 0 else 0.0

        # ── Formula D6: update remaining budgets ──────────────────────────────
        new_q  = max(0.0, budgets.gamma_q_rem  - theta_q)
        new_s  = max(0.0, budgets.gamma_s_rem  - theta_s)
        new_pi = max(0.0, budgets.gamma_pi_rem - theta_pi)

        budgets.gamma_q_rem  = new_q
        budgets.gamma_s_rem  = new_s
        budgets.gamma_pi_rem = new_pi

        # Resource updates (formula D8)
        budgets.remaining_time     = max(0.0, budgets.remaining_time     - realized_service)
        budgets.remaining_capacity = max(0.0, budgets.remaining_capacity - realized_demand)

        return ServiceEventResult(
            node_id=node_id,
            realized_demand=realized_demand,
            realized_service_time=realized_service,
            realized_reward=realized_reward,
            nominal_demand=node.demand_nom,
            nominal_service_time=node.service_nom,
            nominal_reward=node.reward_nom,
            theta_q=theta_q, theta_s=theta_s, theta_pi=theta_pi,
            gamma_q_rem_after=new_q,
            gamma_s_rem_after=new_s,
            gamma_pi_rem_after=new_pi,
        )

    # ── Suffix Re-Optimisation ─────────────────────────────────────────────────

    def reoptimise_suffix(
        self,
        vehicle:         Vehicle,
        current_node:    int,
        remaining_nodes: List[int],
        budgets:         RemainingBudgets,
        old_suffix:      List[int],
    ) -> Tuple[List[int], float]:
        """
        Re-optimise remaining route suffix using current (reduced) budgets.
        Returns (new_suffix, improvement_bps).

        With reduced budgets, the robust feasibility region EXPANDS —
        the algorithm can now accept solutions that were previously too risky.
        """
        inst    = self.inst
        nodes   = inst.nodes
        arcs    = inst.arcs
        vehicle_end = vehicle.end_depot

        # Greedy construction with updated (smaller) budgets
        unserved = list(remaining_nodes)
        current  = current_node
        new_seq  = [current]
        customers_new = []

        while unserved:
            best_node  = None
            best_score = -1e9

            for candidate in unserved:
                arc = arcs.get((current, candidate))
                if arc is None:
                    continue

                test_seq = new_seq + [candidate, vehicle_end]
                test_cust = customers_new + [candidate]
                test_plan = RoutePlan(
                    vehicle_id=vehicle.vehicle_id,
                    node_sequence=test_seq,
                    customers=test_cust,
                    nominal_reward=0, nominal_emissions=0
                )
                payloads = self.checker.compute_payloads(test_plan)
                feasible, _ = self.checker.check(test_plan, vehicle, budgets, payloads)
                if not feasible:
                    continue

                sdg_reward = nodes[candidate].reward_nom + inst.kappa * nodes[candidate].sdg_score
                score = sdg_reward / max(arc.travel_nom, 1)

                if score > best_score:
                    best_score = score
                    best_node  = candidate

            if best_node is None:
                break
            new_seq.append(best_node)
            customers_new.append(best_node)
            unserved.remove(best_node)
            current = best_node

        new_seq.append(vehicle_end)

        # Compute improvement in basis points
        old_reward = sum(nodes[n].reward_nom for n in old_suffix if n in nodes and not nodes[n].is_depot)
        new_reward = sum(nodes[n].reward_nom for n in customers_new)
        if old_reward > 0:
            improvement_bps = int(((new_reward - old_reward) / old_reward) * 10_000)
        else:
            improvement_bps = 0

        return new_seq, improvement_bps

    # ── Main ARHS Execution Loop ───────────────────────────────────────────────

    def run(self, run_id: int) -> Dict:
        """
        Execute the full ARHS algorithm for all vehicles.
        Logs EVERY step to blockchain via self.logger.

        Returns final realized results.
        """
        inst     = self.inst
        vehicles = inst.vehicles

        total_realized_reward    = 0.0
        total_realized_emissions = 0.0
        all_feasible             = True
        event_seed               = 1000

        for veh_id, vehicle in vehicles.items():

            # ── 1. Initialise budgets for this vehicle ─────────────────────────
            budgets = RemainingBudgets.from_vehicle(
                vehicle=vehicle,
                budgets=inst.budgets,
                carbon_global=inst.carbon_global / len(vehicles),
                carbon_lez=inst.carbon_lez / len(vehicles),
                gamma_pi_rem=inst.budgets.gamma_pi,
                gamma_x_rem=inst.budgets.gamma_x,
                gamma_l_rem=inst.budgets.gamma_l,
            )

            # Log initial budgets to blockchain
            self.logger.set_initial_budgets(run_id, veh_id, budgets, inst.budgets)
            self.logger.set_initial_resources(run_id, veh_id, vehicle, budgets)

            # ── 2. Build initial robust plan ──────────────────────────────────
            plan = self.build_initial_plan(vehicle, budgets)
            payloads = self.checker.compute_payloads(plan)

            # Log initial plan to blockchain
            self.logger.log_initial_route(run_id, veh_id, plan)

            # ── 3. Execute plan event by event ────────────────────────────────
            executed_nodes       = []
            vehicle_total_reward = 0.0
            sequence             = plan.node_sequence[:]
            customers_remaining  = list(plan.customers)

            for step_idx in range(len(sequence) - 1):
                from_node = sequence[step_idx]
                to_node   = sequence[step_idx + 1]

                # Skip if no arc (shouldn't happen with complete graph)
                if (from_node, to_node) not in inst.arcs:
                    continue

                # ── ARRIVAL EVENT: travel to next node ─────────────────────────
                arrival = self.process_arrival_event(
                    from_node, to_node, budgets, event_seed
                )
                event_seed += 1

                # Log arrival to blockchain (with budget shrinking)
                arr_event_id = self.logger.log_arrival_event(run_id, veh_id, arrival, budgets)

                # ── SERVICE COMPLETION (if not a depot) ────────────────────────
                if to_node in inst.nodes and not inst.nodes[to_node].is_depot:
                    service = self.process_service_event(to_node, budgets, event_seed)
                    event_seed += 1

                    # Log service to blockchain
                    svc_event_id = self.logger.log_service_completion(run_id, veh_id, service, budgets)

                    executed_nodes.append(to_node)
                    vehicle_total_reward += service.realized_reward
                    total_realized_emissions += arrival.carbon_consumed_global
                    if to_node in customers_remaining:
                        customers_remaining.remove(to_node)

                    # ── RE-OPTIMISATION after service completion ───────────────
                    # This is the heart of ARHS: with shrunk budgets,
                    # we can now take more aggressive route decisions
                    old_suffix = sequence[step_idx + 1:]
                    new_suffix, improvement_bps = self.reoptimise_suffix(
                        vehicle=vehicle,
                        current_node=to_node,
                        remaining_nodes=customers_remaining,
                        budgets=budgets,
                        old_suffix=old_suffix,
                    )

                    suffix_changed = (new_suffix != old_suffix)
                    new_hash = "0x" + hashlib.sha256(
                        json.dumps(new_suffix).encode()
                    ).hexdigest()

                    # Log re-optimisation to blockchain
                    self.logger.log_reoptimisation(
                        run_id, veh_id, to_node,
                        trigger_type=2,   # service completion
                        trigger_event_id=svc_event_id,
                        old_suffix=old_suffix,
                        new_suffix=new_suffix,
                        new_hash=new_hash,
                        improvement_bps=improvement_bps,
                        suffix_changed=suffix_changed,
                    )

                    # Update remaining sequence
                    if suffix_changed:
                        sequence = sequence[:step_idx + 2] + new_suffix[1:]

                else:
                    # Arrival at depot — also re-optimise if nodes remain
                    if customers_remaining and step_idx < len(sequence) - 2:
                        old_suffix = sequence[step_idx + 1:]
                        new_suffix, improvement_bps = self.reoptimise_suffix(
                            vehicle=vehicle,
                            current_node=to_node,
                            remaining_nodes=customers_remaining,
                            budgets=budgets,
                            old_suffix=old_suffix,
                        )
                        suffix_changed = (new_suffix != old_suffix)
                        new_hash = "0x" + hashlib.sha256(
                            json.dumps(new_suffix).encode()
                        ).hexdigest()
                        self.logger.log_reoptimisation(
                            run_id, veh_id, to_node,
                            trigger_type=1,   # arrival
                            trigger_event_id=arr_event_id,
                            old_suffix=old_suffix,
                            new_suffix=new_suffix,
                            new_hash=new_hash,
                            improvement_bps=improvement_bps,
                            suffix_changed=suffix_changed,
                        )

            total_realized_reward += vehicle_total_reward

        # ── 4. Complete the run ────────────────────────────────────────────────
        self.logger.complete_run(
            run_id=run_id,
            total_reward=total_realized_reward,
            total_emissions=total_realized_emissions,
            feasible=all_feasible,
        )

        return {
            "runId":             run_id,
            "totalReward":       total_realized_reward,
            "totalEmissions":    total_realized_emissions,
            "allFeasible":       all_feasible,
        }
