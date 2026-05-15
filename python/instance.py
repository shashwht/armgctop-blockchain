"""
instance.py
===========
ARMG-CTOP problem instance definition.

A small but structurally complete instance inspired by the paper:
  - 12 customer nodes + 2 depots (14 locations total)
  - 2 vehicles with different capacities and emission profiles
  - 1 low-emission zone covering nodes 4-8 and their arcs
  - 3 customer clusters for fairness quotas
  - Full uncertainty parameters: nominal + deviation for every parameter
  - Uncertainty budgets: Gamma^pi, Gamma^q, Gamma^s, Gamma^tau, Gamma^x, Gamma^l

All nodes are loosely inspired by Istanbul districts (the paper uses Turkish retail data).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple


# ─── Node ────────────────────────────────────────────────────────────────────

@dataclass
class Node:
    """A customer location or depot."""
    node_id:     int
    name:        str
    is_depot:    bool
    cluster_id:  int          # 0 for depots, 1-3 for customer clusters
    # Demand (kg) — uncertain
    demand_nom:  float = 0.0
    demand_dev:  float = 0.0
    # Service time (minutes) — uncertain
    service_nom: float = 0.0
    service_dev: float = 0.0
    # Reward — uncertain
    reward_nom:  float = 0.0
    reward_dev:  float = 0.0
    # SDG sustainability score (deterministic)
    sdg_score:   float = 0.0
    # Coordinates (for reference)
    lat:         float = 0.0
    lon:         float = 0.0


# ─── Arc ─────────────────────────────────────────────────────────────────────

@dataclass
class Arc:
    """A directed arc between two locations."""
    from_node:    int
    to_node:      int
    # Travel time (minutes) — uncertain
    travel_nom:   float = 0.0
    travel_dev:   float = 0.0
    # Distance (km) — deterministic
    distance_km:  float = 0.0
    # Emissions coefficients (gCO2e/km)
    # Baseline (empty-load) — uncertain
    emis_base_nom: float = 0.0
    emis_base_dev: float = 0.0
    # Payload coefficient (gCO2e/(km·kg)) — uncertain
    emis_load_nom: float = 0.0
    emis_load_dev: float = 0.0
    # Whether this arc is inside the low-emission zone
    in_lez:       bool = False


# ─── Vehicle ─────────────────────────────────────────────────────────────────

@dataclass
class Vehicle:
    """A vehicle in the heterogeneous fleet."""
    vehicle_id:   int
    name:         str
    capacity_kg:  float    # max payload (kg)
    time_limit:   float    # max route duration (minutes)
    start_depot:  int      # depot node_id
    end_depot:    int      # may differ from start (open tour)


# ─── Uncertainty Budgets ──────────────────────────────────────────────────────

@dataclass
class UncertaintyBudgets:
    """
    Gamma budgets for each uncertainty family.
    Gamma = k means at most k parameters can simultaneously hit their
    worst-case deviation (Bertsimas-Sim framework, paper Section A.2).
    """
    gamma_pi:  float = 1.0   # reward (objective, downside)
    gamma_q:   float = 2.0   # demand (per vehicle)
    gamma_s:   float = 2.0   # service time (per vehicle)
    gamma_tau: float = 3.0   # travel time (per vehicle)
    gamma_x:   float = 2.0   # baseline emissions (global)
    gamma_l:   float = 2.0   # payload emissions (global)


# ─── Full Instance ────────────────────────────────────────────────────────────

@dataclass
class ARMGCTOPInstance:
    """Complete ARMG-CTOP problem instance."""
    name:      str
    nodes:     Dict[int, Node]
    arcs:      Dict[Tuple[int,int], Arc]
    vehicles:  Dict[int, Vehicle]
    budgets:   UncertaintyBudgets
    # Cluster quotas: cluster_id -> minimum nodes to serve
    cluster_quotas: Dict[int, int]
    # Global carbon budget (gCO2e)
    carbon_global: float
    # Low-emission zone carbon budget (gCO2e)
    carbon_lez:    float
    # SDG reward conversion factor (kappa in paper)
    kappa:         float = 10.0
    # Emissions shadow price (lambda in paper)
    lambda_emis:   float = 0.005


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_istanbul_instance() -> ARMGCTOPInstance:
    """
    Build a small but structurally complete ARMG-CTOP instance.

    Layout:
      Depots:    0 (Kadikoy), 1 (Sisli)
      Cluster 1: nodes 2-5  (European side — Besiktas, Levent, Maslak, Sariyer)
      Cluster 2: nodes 6-9  (Asian side — Uskudar, Umraniye, Maltepe, Kartal)
      Cluster 3: nodes 10-13 (Central — Beyoglu, Fatih, Bakirkoy, Avcilar)

    Low-emission zone: covers nodes 6, 7, 8, 9 and all their incident arcs.
    """

    nodes: Dict[int, Node] = {}
    arcs:  Dict[Tuple[int,int], Arc] = {}

    # ── Depots ────────────────────────────────────────────────────────────────

    nodes[0] = Node(0, "Depot-Kadikoy",  is_depot=True,  cluster_id=0, lat=40.990, lon=29.023)
    nodes[1] = Node(1, "Depot-Sisli",    is_depot=True,  cluster_id=0, lat=41.061, lon=28.987)

    # ── Cluster 1: European side ──────────────────────────────────────────────
    nodes[2]  = Node(2,  "Besiktas",   is_depot=False, cluster_id=1,
                     demand_nom=120, demand_dev=20,
                     service_nom=45, service_dev=10,
                     reward_nom=300, reward_dev=15,
                     sdg_score=6.5,  lat=41.043, lon=29.007)

    nodes[3]  = Node(3,  "Levent",     is_depot=False, cluster_id=1,
                     demand_nom=180, demand_dev=30,
                     service_nom=50, service_dev=12,
                     reward_nom=350, reward_dev=20,
                     sdg_score=7.2,  lat=41.079, lon=29.012)

    nodes[4]  = Node(4,  "Maslak",     is_depot=False, cluster_id=1,
                     demand_nom=200, demand_dev=35,
                     service_nom=60, service_dev=15,
                     reward_nom=400, reward_dev=25,
                     sdg_score=8.1,  lat=41.106, lon=29.022)

    nodes[5]  = Node(5,  "Sariyer",    is_depot=False, cluster_id=1,
                     demand_nom=90,  demand_dev=15,
                     service_nom=40, service_dev=8,
                     reward_nom=250, reward_dev=10,
                     sdg_score=5.8,  lat=41.167, lon=29.056)

    # ── Cluster 2: Asian side (inside LEZ) ───────────────────────────────────
    nodes[6]  = Node(6,  "Uskudar",    is_depot=False, cluster_id=2,
                     demand_nom=150, demand_dev=25,
                     service_nom=55, service_dev=12,
                     reward_nom=320, reward_dev=18,
                     sdg_score=7.8,  lat=41.022, lon=29.015)

    nodes[7]  = Node(7,  "Umraniye",   is_depot=False, cluster_id=2,
                     demand_nom=220, demand_dev=40,
                     service_nom=65, service_dev=15,
                     reward_nom=420, reward_dev=28,
                     sdg_score=8.5,  lat=41.018, lon=29.122)

    nodes[8]  = Node(8,  "Maltepe",    is_depot=False, cluster_id=2,
                     demand_nom=160, demand_dev=28,
                     service_nom=50, service_dev=10,
                     reward_nom=340, reward_dev=20,
                     sdg_score=7.3,  lat=40.923, lon=29.135)

    nodes[9]  = Node(9,  "Kartal",     is_depot=False, cluster_id=2,
                     demand_nom=140, demand_dev=22,
                     service_nom=45, service_dev=9,
                     reward_nom=310, reward_dev=16,
                     sdg_score=6.9,  lat=40.890, lon=29.186)

    # ── Cluster 3: Central ────────────────────────────────────────────────────
    nodes[10] = Node(10, "Beyoglu",    is_depot=False, cluster_id=3,
                     demand_nom=100, demand_dev=18,
                     service_nom=45, service_dev=10,
                     reward_nom=280, reward_dev=12,
                     sdg_score=6.2,  lat=41.033, lon=28.977)

    nodes[11] = Node(11, "Fatih",      is_depot=False, cluster_id=3,
                     demand_nom=130, demand_dev=22,
                     service_nom=50, service_dev=11,
                     reward_nom=300, reward_dev=15,
                     sdg_score=6.8,  lat=41.014, lon=28.940)

    nodes[12] = Node(12, "Bakirkoy",   is_depot=False, cluster_id=3,
                     demand_nom=170, demand_dev=30,
                     service_nom=55, service_dev=13,
                     reward_nom=360, reward_dev=22,
                     sdg_score=7.5,  lat=40.978, lon=28.873)

    nodes[13] = Node(13, "Avcilar",    is_depot=False, cluster_id=3,
                     demand_nom=145, demand_dev=24,
                     service_nom=50, service_dev=12,
                     reward_nom=330, reward_dev=18,
                     sdg_score=7.1,  lat=40.978, lon=28.722)

    # ── Arcs (representative subset — full graph is complete directed) ────────
    # We define arcs between key pairs; the rest follow symmetry with noise.
    # Format: (from, to): travel_nom, travel_dev, distance_km, in_lez
    arc_definitions = [
        # Depot connections
        (0, 2,  18, 4,  12.0, False), (0, 6,  12, 3,   8.0, False),
        (0, 10, 15, 3,  10.0, False), (0, 11, 20, 4,  13.0, False),
        (1, 2,  12, 3,   8.0, False), (1, 3,  15, 3,  10.0, False),
        (1, 4,  20, 4,  14.0, False), (1, 10, 10, 2,   7.0, False),
        # Cluster 1 internal
        (2, 3,  14, 3,   9.0, False), (3, 4,  12, 2,   8.0, False),
        (4, 5,  18, 4,  12.0, False), (2, 5,  28, 6,  20.0, False),
        # Cluster 1 → 2 (crossing Bosphorus — longer)
        (2, 6,  35, 8,  25.0, False), (3, 7,  40, 9,  30.0, False),
        (4, 7,  45, 10, 34.0, False),
        # Cluster 2 internal (in LEZ)
        (6, 7,  25, 6,  18.0, True),  (7, 8,  30, 7,  22.0, True),
        (8, 9,  20, 5,  15.0, True),  (6, 9,  40, 9,  30.0, True),
        # Cluster 2 → 0 (depot)
        (6, 0,  12, 3,   8.0, False), (7, 0,  30, 7,  22.0, False),
        (8, 0,  25, 6,  18.0, False), (9, 0,  35, 8,  26.0, False),
        # Cluster 3 internal
        (10, 11, 12, 3,  8.0, False), (11, 12, 18, 4, 12.0, False),
        (12, 13, 22, 5, 16.0, False), (10, 12, 25, 5, 18.0, False),
        # Cluster 3 → depot
        (10, 1,  10, 2,  7.0, False), (11, 0,  20, 4, 14.0, False),
        (12, 0,  25, 5, 18.0, False), (13, 0,  35, 8, 26.0, False),
        (13, 1,  40, 9, 30.0, False),
        # Cross-cluster connections
        (5, 4,  18, 4, 12.0, False),  (9, 8,  20, 5, 15.0, True),
        (11, 10, 12, 3,  8.0, False), (12, 11, 18, 4, 12.0, False),
        (3, 2,  14, 3,  9.0, False),  (7, 6,  25, 6, 18.0, True),
        # Depot to depot
        (0, 1,  30, 6, 22.0, False), (1, 0,  30, 6, 22.0, False),
        # More return arcs
        (2, 0,  18, 4, 12.0, False), (2, 1,  12, 3,  8.0, False),
        (3, 1,  15, 3, 10.0, False), (4, 1,  20, 4, 14.0, False),
        (5, 0,  35, 8, 26.0, False), (5, 1,  30, 7, 22.0, False),
        (10, 0, 15, 3, 10.0, False), (11, 1,  20, 4, 14.0, False),
    ]

    # Emission parameters (gCO2e/km): baseline alpha, payload beta
    # LEZ arcs have slightly higher baseline (older road infrastructure)
    for (fn, tn, tnm, tdev, dist, in_lez) in arc_definitions:
        alpha_nom = 180.0 if in_lez else 160.0
        alpha_dev = 25.0  if in_lez else 20.0
        beta_nom  = 0.8
        beta_dev  = 0.12
        arcs[(fn, tn)] = Arc(
            from_node=fn, to_node=tn,
            travel_nom=float(tnm), travel_dev=float(tdev),
            distance_km=dist,
            emis_base_nom=alpha_nom * dist,
            emis_base_dev=alpha_dev * dist,
            emis_load_nom=beta_nom * dist,
            emis_load_dev=beta_dev * dist,
            in_lez=in_lez
        )
        # Add reverse arc if not already defined
        if (tn, fn) not in arcs and fn != tn:
            arcs[(tn, fn)] = Arc(
                from_node=tn, to_node=fn,
                travel_nom=float(tnm) * 1.1, travel_dev=float(tdev) * 1.1,
                distance_km=dist * 1.05,
                emis_base_nom=alpha_nom * dist * 1.05,
                emis_base_dev=alpha_dev * dist * 1.05,
                emis_load_nom=beta_nom * dist * 1.05,
                emis_load_dev=beta_dev * dist * 1.05,
                in_lez=in_lez
            )

    # ── Vehicles ──────────────────────────────────────────────────────────────
    vehicles = {
        0: Vehicle(0, "Van-Small",  capacity_kg=500,  time_limit=480, start_depot=0, end_depot=0),
        1: Vehicle(1, "Truck-Large",capacity_kg=1000, time_limit=540, start_depot=1, end_depot=0),
    }

    # ── Budgets ───────────────────────────────────────────────────────────────
    budgets = UncertaintyBudgets(
        gamma_pi=1.0, gamma_q=2.0, gamma_s=2.0,
        gamma_tau=3.0, gamma_x=2.0, gamma_l=2.0
    )

    # ── Cluster quotas ────────────────────────────────────────────────────────
    cluster_quotas = {1: 2, 2: 2, 3: 2}   # serve at least 2 nodes per cluster

    return ARMGCTOPInstance(
        name="Istanbul-Small",
        nodes=nodes,
        arcs=arcs,
        vehicles=vehicles,
        budgets=budgets,
        cluster_quotas=cluster_quotas,
        carbon_global=50_000.0,   # gCO2e
        carbon_lez=15_000.0,      # gCO2e within LEZ
        kappa=10.0,
        lambda_emis=0.005,
    )
