"""
blockchain_logger.py
====================
The bridge between the ARHS Python optimizer and the ARMGCTOPChain smart contract.

This is what makes blockchain an ACTIVE COMPONENT inside the optimization —
every algorithmic step calls this logger, which writes to the chain in real time.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List

from web3 import Web3

from .optimizer import (
    ArrivalEventResult, ServiceEventResult,
    RemainingBudgets, RoutePlan
)
from .instance import Vehicle, UncertaintyBudgets

logger = logging.getLogger(__name__)

PRECISION = 1_000_000   # fixed-point multiplier (matches Solidity constant)


def to_fp(value: float) -> int:
    """Convert Python float to fixed-point integer for Solidity."""
    return int(round(value * PRECISION))


class BlockchainLogger:
    """
    Writes every ARHS optimization step to the ARMGCTOPChain smart contract.

    Called directly by the optimizer at each:
      - Run start
      - Initial budget / resource setup
      - Initial route plan
      - Arrival event (with budget shrinking)
      - Service completion event (with budget shrinking)
      - Re-optimisation trigger
      - Run completion
    """

    def __init__(
        self,
        rpc_url:  str  = "http://127.0.0.1:8545",
        abi_dir:  Path = Path(__file__).parent.parent / "abi",
        account_index: int = 0,
    ):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not self.w3.is_connected():
            raise ConnectionError(
                f"Cannot connect to Ethereum node at {rpc_url}.\n"
                "Run:  npx hardhat node"
            )

        abi_dir   = Path(abi_dir)
        abi       = json.loads((abi_dir / "ARMGCTOPChain.json").read_text())
        deploy    = json.loads((abi_dir / "deployment.json").read_text())
        address   = Web3.to_checksum_address(deploy["contractAddress"])

        accounts  = self.w3.eth.accounts
        self.account = accounts[account_index]
        self.w3.eth.default_account = self.account

        self.contract = self.w3.eth.contract(address=address, abi=abi)
        logger.info("BlockchainLogger connected | contract=%s | signer=%s",
                    address, self.account)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _send(self, fn_call) -> Any:
        tx   = fn_call.transact({"from": self.account})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        if rcpt["status"] != 1:
            raise RuntimeError(f"Transaction reverted: {tx.hex()}")
        return rcpt

    def _extract_return(self, rcpt, event_name: str) -> int:
        """Extract return value from event log."""
        try:
            logs = getattr(self.contract.events, event_name)().process_receipt(rcpt)
            if logs:
                args = logs[0]["args"]
                # Return first ID-like field
                for key in ["runId", "eventId", "reoptId", "shockId"]:
                    if key in args:
                        return args[key]
        except Exception:
            pass
        return 0

    # ── Run Lifecycle ─────────────────────────────────────────────────────────

    def start_run(self, num_vehicles: int, num_nodes: int, num_depots: int) -> int:
        """Start a new optimization run on-chain. Returns runId."""
        rcpt = self._send(
            self.contract.functions.startRun(num_vehicles, num_nodes, num_depots)
        )
        logs = self.contract.events.OptimizationStarted().process_receipt(rcpt)
        run_id = logs[0]["args"]["runId"]
        logger.info("Run started on-chain | runId=%d | gasUsed=%d",
                    run_id, rcpt["gasUsed"])
        return run_id

    def set_initial_budgets(
        self,
        run_id:    int,
        vehicle_id: int,
        budgets:   RemainingBudgets,
        nominal:   UncertaintyBudgets,
    ) -> None:
        """Log initial uncertainty budgets for a vehicle."""
        self._send(self.contract.functions.setInitialBudgets(
            run_id, vehicle_id,
            to_fp(nominal.gamma_pi),
            to_fp(nominal.gamma_q),
            to_fp(nominal.gamma_s),
            to_fp(nominal.gamma_tau),
            to_fp(nominal.gamma_x),
            to_fp(nominal.gamma_l),
        ))
        logger.debug("Initial budgets set | run=%d vehicle=%d", run_id, vehicle_id)

    def set_initial_resources(
        self,
        run_id:    int,
        vehicle_id: int,
        vehicle:   Vehicle,
        budgets:   RemainingBudgets,
    ) -> None:
        """Log initial resource state for a vehicle."""
        self._send(self.contract.functions.setInitialResources(
            run_id, vehicle_id,
            to_fp(vehicle.time_limit),
            to_fp(vehicle.capacity_kg),
            to_fp(budgets.remaining_carbon_global),
            to_fp(budgets.remaining_carbon_lez),
            vehicle.start_depot,
        ))
        logger.debug("Initial resources set | run=%d vehicle=%d", run_id, vehicle_id)

    def log_initial_route(
        self,
        run_id:    int,
        vehicle_id: int,
        plan:      RoutePlan,
    ) -> None:
        """Log initial robust route plan to chain."""
        plan_hash_bytes = bytes.fromhex(plan.plan_hash.removeprefix("0x").ljust(64, "0")[:64])
        self._send(self.contract.functions.logInitialRoute(
            run_id, vehicle_id,
            plan.node_sequence,
            plan_hash_bytes,
            to_fp(plan.nominal_reward),
            to_fp(plan.nominal_emissions),
        ))
        logger.info(
            "Initial route logged | run=%d vehicle=%d sequence=%s reward=%.1f",
            run_id, vehicle_id, plan.node_sequence, plan.nominal_reward
        )

    # ── Event-Driven Execution ────────────────────────────────────────────────

    def log_arrival_event(
        self,
        run_id:    int,
        vehicle_id: int,
        event:     ArrivalEventResult,
        budgets:   RemainingBudgets,
    ) -> int:
        """
        Log an arrival event to chain.
        Triggers on-chain budget shrinking (formulas D1-D4).
        Returns the on-chain eventId.
        """
        rcpt = self._send(self.contract.functions.logArrivalEvent(
            run_id, vehicle_id,
            event.from_node, event.to_node,
            # Realized
            to_fp(event.realized_travel),
            to_fp(event.realized_base_emissions),
            to_fp(event.realized_payload_emissions),
            # Nominal
            to_fp(event.nominal_travel),
            to_fp(event.nominal_base_emissions),
            to_fp(event.nominal_payload_emissions),
            # Theta consumptions
            to_fp(event.theta_tau),
            to_fp(event.theta_x),
            to_fp(event.theta_l),
            # Resources consumed
            to_fp(event.time_consumed),
            to_fp(event.carbon_consumed_global),
            to_fp(event.carbon_consumed_lez),
        ))
        logs = self.contract.events.ArrivalRevealed().process_receipt(rcpt)
        event_id = logs[0]["args"].get("runId", 0) if logs else 0

        logger.info(
            "Arrival logged on-chain | run=%d veh=%d arc=(%d->%d) "
            "tau_realized=%.1f theta_tau=%.3f gamma_tau_rem=%.3f",
            run_id, vehicle_id, event.from_node, event.to_node,
            event.realized_travel, event.theta_tau, event.gamma_tau_rem_after
        )
        return self.contract.functions.totalArrivalEvents().call()

    def log_service_completion(
        self,
        run_id:    int,
        vehicle_id: int,
        event:     ServiceEventResult,
        budgets:   RemainingBudgets,
    ) -> int:
        """
        Log a service completion event to chain.
        Triggers on-chain budget shrinking (formulas D5-D7).
        Returns the on-chain eventId.
        """
        self._send(self.contract.functions.logServiceCompletion(
            run_id, vehicle_id, event.node_id,
            # Realized
            to_fp(event.realized_demand),
            to_fp(event.realized_service_time),
            to_fp(event.realized_reward),
            # Nominal
            to_fp(event.nominal_demand),
            to_fp(event.nominal_service_time),
            to_fp(event.nominal_reward),
            # Theta consumptions
            to_fp(event.theta_q),
            to_fp(event.theta_s),
            to_fp(event.theta_pi),
        ))
        logger.info(
            "Service logged on-chain | run=%d veh=%d node=%d "
            "reward_realized=%.1f theta_pi=%.3f gamma_pi_rem=%.3f",
            run_id, vehicle_id, event.node_id,
            event.realized_reward, event.theta_pi, event.gamma_pi_rem_after
        )
        return self.contract.functions.totalServiceEvents().call()

    def log_reoptimisation(
        self,
        run_id:         int,
        vehicle_id:     int,
        current_node:   int,
        trigger_type:   int,
        trigger_event_id: int,
        old_suffix:     List[int],
        new_suffix:     List[int],
        new_hash:       str,
        improvement_bps: int,
        suffix_changed: bool,
    ) -> int:
        """Log a suffix re-optimisation to chain. Returns reoptId."""
        hash_bytes = bytes.fromhex(new_hash.removeprefix("0x").ljust(64, "0")[:64])
        self._send(self.contract.functions.logReoptimization(
            run_id, vehicle_id, current_node,
            trigger_type, trigger_event_id,
            old_suffix, new_suffix,
            hash_bytes,
            max(0, improvement_bps),
            suffix_changed,
        ))
        logger.info(
            "Re-opt logged on-chain | run=%d veh=%d node=%d "
            "changed=%s improvement=%d bps",
            run_id, vehicle_id, current_node, suffix_changed, improvement_bps
        )
        return self.contract.functions.totalReoptRecords().call()

    def complete_run(
        self,
        run_id:           int,
        total_reward:     float,
        total_emissions:  float,
        feasible:         bool,
    ) -> None:
        """Mark the optimization run as complete on-chain."""
        self._send(self.contract.functions.completeRun(
            run_id,
            to_fp(total_reward),
            to_fp(total_emissions),
            feasible,
        ))
        logger.info(
            "Run completed on-chain | runId=%d reward=%.1f emissions=%.1f feasible=%s",
            run_id, total_reward, total_emissions, feasible
        )
