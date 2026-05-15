"""
demo.py
=======
End-to-end demonstration of ARMG-CTOP with blockchain integration.

Run AFTER deploying the contract:
    python -m python.demo
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime

from .instance import build_istanbul_instance
from .optimizer import ARHSOptimizer
from .blockchain_logger import BlockchainLogger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)

SEP = "=" * 70

def main():
    print(f"\n{SEP}")
    print("  ARMG-CTOP Adaptive Robust Optimization")
    print("  Blockchain-Integrated ARHS Execution")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)

    # ── Connect to blockchain ──────────────────────────────────────────────
    print("\n[1/4] Connecting to local Hardhat blockchain...")
    try:
        log = BlockchainLogger()
    except (ConnectionError, FileNotFoundError) as e:
        print(f"\nERROR: {e}")
        print("Please run:")
        print("  npx hardhat node")
        print("  npx hardhat run scripts/deploy.js --network localhost")
        sys.exit(1)
    print("      Connected.")

    # ── Build problem instance ─────────────────────────────────────────────
    print("\n[2/4] Building Istanbul ARMG-CTOP instance...")
    inst = build_istanbul_instance()
    print(f"      {len(inst.nodes)-2} customers, {len(inst.vehicles)} vehicles, "
          f"2 depots, 1 LEZ")
    print(f"      Carbon budget: {inst.carbon_global:.0f} gCO2e global, "
          f"{inst.carbon_lez:.0f} gCO2e LEZ")

    # ── Start optimization run on blockchain ──────────────────────────────
    print("\n[3/4] Starting optimization run on blockchain...")
    customer_count = len([n for n in inst.nodes.values() if not n.is_depot])
    depot_count    = len([n for n in inst.nodes.values() if n.is_depot])
    run_id = log.start_run(
        num_vehicles=len(inst.vehicles),
        num_nodes=customer_count,
        num_depots=depot_count,
    )
    print(f"      Run ID {run_id} started on-chain.")

    # ── Run ARHS (every step logs to blockchain) ───────────────────────────
    print("\n[4/4] Running ARHS algorithm...")
    print("      (Every arrival event, service completion,")
    print("       budget shrink, and re-optimisation is")
    print("       recorded on blockchain in real time)\n")

    optimizer = ARHSOptimizer(instance=inst, logger=log, seed=42)
    result    = optimizer.run(run_id=run_id)

    # ── Print results ──────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  EXECUTION COMPLETE")
    print(SEP)
    print(f"  Run ID              : {result['runId']}")
    print(f"  Total reward        : {result['totalReward']:.2f}")
    print(f"  Total emissions     : {result['totalEmissions']:.2f} gCO2e")
    print(f"  All feasible        : {result['allFeasible']}")

    print(f"\n{SEP}")
    print("  ON-CHAIN AUDIT TRAIL")
    print(SEP)

    from .blockchain_logger import BlockchainLogger as BL
    c = log.contract
    print(f"  Total runs          : {c.functions.totalRuns().call()}")
    print(f"  Arrival events      : {c.functions.totalArrivalEvents().call()}")
    print(f"  Service events      : {c.functions.totalServiceEvents().call()}")
    print(f"  Re-optimisations    : {c.functions.totalReoptRecords().call()}")

    run_data = c.functions.runs(run_id).call()
    print(f"\n  Run completed       : {run_data[6]}")
    print(f"  Realized reward     : {run_data[7] / 1_000_000:.2f}")
    print(f"  All feasible        : {run_data[9]}")

    print(f"\n{SEP}")
    print("  Every step above is permanently recorded on blockchain.")
    print("  The blockchain witnessed the entire optimization in real time.")
    print(f"{SEP}\n")


if __name__ == "__main__":
    main()
